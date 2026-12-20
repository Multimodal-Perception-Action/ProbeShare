"""Batched rollout adapters for the official RoboJEPA predictor."""

import json
import os
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.nn import functional as F

from probeshare.geometry import imagined_inputs

from .common import CHECKPOINTS, VENDOR, WORK, save


def embodiment_id(world_model, name):
    available = list(world_model.model.embodiment_list)
    if name in available:
        return available.index(name)
    alternate = (
        name.removesuffix("_state_delta")
        if name.endswith("_state_delta")
        else name + "_state_delta"
    )
    return available.index(alternate)


class NativeBackend:
    """Run the frozen one-step model using the published mixed precision policy."""

    def __init__(self, compiled=True, attention="sdpa"):
        from app.robo_jepa.world_model import WorldModel

        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
        if compiled:
            import torch._dynamo.config as dynamo
            import torch._inductor.config as inductor

            inductor.compile_threads = 4
            dynamo.cache_size_limit = 128
            dynamo.accumulated_cache_size_limit = 2048
        self.model_size = "1b"
        self.checkpoint_path = CHECKPOINTS / "cooldown_1b_300k.pth.tar"
        if attention not in ("sdpa", "sdpa_cudnn"):
            raise ValueError(f"Unknown attention backend: {attention}")
        config_dir = WORK / ("wm-1b-" + attention)
        config = json.loads((VENDOR / "robo_jepa/configs/released/wm-1b/config.json").read_text())
        config.update(attn_impl=attention, use_activation_checkpointing=False)
        save(config_dir / "config.json", config)
        self.wm = WorldModel.load_pretrained(
            str(config_dir),
            weights_filename=str(self.checkpoint_path),
            load_encoder=False,
            load_decoder=False,
            device="cuda",
        )
        self.mode = "default"
        self.wm.eval()
        self.wm.transition_model.requires_grad_(False)
        self.model = self.wm.model
        self.compiled = compiled
        self.programs = {}
        self.compile_records = []
        m = self.model
        self.cache_len = m.attn_depth
        assert self.cache_len == 8
        self.cache_shape = (
            m.depth,
            m.num_kv_heads or m.num_heads,
            self.cache_len,
            m.num_views * m.grid_height * m.grid_width + m.action_tokens + m.state_tokens,
            m.predictor_embed_dim // m.num_heads,
        )
        assert self.cache_shape[-2] == 602

    def empty_cache(self, batch):
        d, heads, length, tokens, dim = self.cache_shape
        k = torch.zeros((d, batch, heads, length, tokens, dim), device="cuda", dtype=torch.bfloat16)
        return k, torch.zeros_like(k)

    def program(self, step, batch):
        from app.robo_jepa.inference.aot_compile import MixedPrecisionStepModule

        effective = min(step, self.cache_len)
        key = (effective, batch)
        if key not in self.programs:
            module = MixedPrecisionStepModule(self.wm.transition_model, effective, effective).eval()
            self.programs[key] = (
                torch.compile(module, fullgraph=True, dynamic=False, mode=self.mode)
                if self.compiled
                else module
            )
        return self.programs[key]

    @torch.inference_mode()
    def step(self, z, actions, states, cache, step, view_map=None, embodiment_ids=None):
        b = len(z)
        z = z.reshape(b, 1, 2, 15, 20, 1664).float()
        actions = actions.reshape(b, 1, -1).float()
        states = states.reshape(b, 1, -1).float()
        assert (
            actions.shape[-1] == self.model.action_dim and states.shape[-1] == self.model.state_dim
        )
        if view_map is None:
            view_map = torch.tensor([[0, 2]], device="cuda").expand(b, -1)
        if embodiment_ids is None:
            embodiment_ids = torch.zeros((b, 1), device="cuda", dtype=torch.long)
        offset = torch.tensor(max(0, step - self.cache_len), device="cuda", dtype=torch.long)
        out, k, v = self.program(step, b)(
            z.contiguous(),
            actions.contiguous(),
            states.contiguous(),
            cache[0],
            cache[1],
            view_map.contiguous(),
            embodiment_ids.contiguous(),
            offset,
        )
        return out.reshape(b, 600, 1664).float(), (k, v)

    @torch.inference_mode()
    def warm(self, step, batch):
        z = torch.zeros((batch, 600, 1664), device="cuda")
        a = torch.zeros((batch, 64), device="cuda")
        cache = self.empty_cache(batch)
        start = time.perf_counter()
        self.step(z, a, a, cache, step)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        self.compile_records.append(dict(step=step, batch=batch, seconds=seconds))
        print("NATIVE_PROGRAM_READY", step, batch, round(seconds, 2), flush=True)


def state_sequence(initial, actions):
    n, h, _ = actions.shape
    states = np.empty((n, h, 7), np.float32)
    s = np.broadcast_to(initial, (n, 7)).copy()
    for t in range(h):
        states[:, t] = s
        s = s.copy()
        s[:, :3] += actions[:, t, :3]
        s[:, 3:6] = (
            Rotation.from_euler("xyz", actions[:, t, 3:6]) * Rotation.from_euler("xyz", s[:, 3:6])
        ).as_euler("xyz")
        s[:, 6] = (s[:, 6] + actions[:, t, 6]).clip(0, 1)
    return torch.from_numpy(states).cuda()


class DroidTeacher:
    # DROID labels/evaluation use the recorded frame cadence.
    action_repeat = 1

    def __init__(self, backend, clip, mode="planning", batch=8, prefix_index=0):
        self.backend = backend
        self.mode = mode
        self.batch = batch
        self.pad_batch = True
        self.position = prefix_index + 1
        video = clip["features"].cuda()
        if backend.wm.encoder_layernorm:
            video = F.layer_norm(video, (video.shape[-1],))
        self.video = video.reshape(1, video.shape[1], 600, 1664).float()
        self.actions = clip["action"].cuda().float()
        self.states = clip["state"].cuda().float()
        self.view_map = clip["view_list"].cuda()
        self.embodiment_ids = torch.tensor(
            [[embodiment_id(backend.wm, clip["embodiment"][0])]], device="cuda", dtype=torch.long
        )
        self.prefix = backend.empty_cache(1)
        for t in range(prefix_index + 1):
            bootstrap, self.prefix = backend.step(
                self.video[:, t],
                self.actions[:, t],
                self.states[:, t],
                self.prefix,
                t,
                self.view_map,
                self.embodiment_ids,
            )
        current = bootstrap if mode == "recorded" else self.video[:, prefix_index + 1]
        self.case = dict(
            prev=self.video[:, prefix_index],
            cur=current,
            state=self.states[:, prefix_index + 1, :7],
            goal=current,
            previous_state=self.states[:, prefix_index, :7],
            previous_action=self.actions[:, prefix_index, :7],
            view_map=self.view_map,
            embodiment_ids=self.embodiment_ids,
        )
        self.prefix_calls = prefix_index + 1
        self.goals = None

    def prepare_inputs(self, actions):
        n, h, dim = actions.shape
        assert dim == 7 and self.mode in ("planning", "recorded")
        aa = F.pad(actions, (0, 57))
        if self.mode == "recorded":
            ss = self.states[:, self.position : self.position + h].expand(n, -1, -1)
            assert ss.shape[1] == h
        else:
            ss = F.pad(
                state_sequence(self.case["state"][0].cpu().numpy(), actions.cpu().numpy()), (0, 57)
            )
        return aa, ss

    @torch.inference_mode()
    def run(self, actions, coords=None, full=False, target=None, terminal_only=False):
        assert target is None, "Use observed goals explicitly; true future scoring is outside run"
        actions = torch.as_tensor(actions, device="cuda").float()
        n, h, _ = actions.shape
        aa, ss, repeat = imagined_inputs(self, actions)
        features = []
        scores = []
        step_scores = []
        goal = self.case["goal"].reshape(1, 600, 1664)
        for lo in range(0, n, self.batch):
            hi = min(n, lo + self.batch)
            valid = hi - lo
            b = self.batch
            ba = aa[lo:hi]
            bs = ss[lo:hi]
            if valid < b:
                ba = torch.cat([ba, ba[-1:].expand(b - valid, -1, -1)])
                bs = torch.cat([bs, bs[-1:].expand(b - valid, -1, -1)])
            cache = tuple(x.expand(-1, b, -1, -1, -1, -1).contiguous() for x in self.prefix)
            z = self.case["cur"].expand(b, -1, -1)
            trace = []
            costs = []
            for sub in range(h * repeat):
                z, cache = self.backend.step(
                    z,
                    ba[:, sub],
                    bs[:, sub],
                    cache,
                    self.position + sub,
                    self.view_map.expand(b, -1),
                    self.embodiment_ids.expand(b, -1),
                )
                if (sub + 1) % repeat:
                    continue
                t = sub // repeat
                if full and (not terminal_only or t == h - 1):
                    trace.append(z[:valid].to(torch.bfloat16).cpu())
                elif coords is not None and (not terminal_only or t == h - 1):
                    trace.append(z[:valid].flatten(1)[:, coords].cpu().float())
                if self.goals is not None:
                    costs.append(
                        (z[:valid] - self.goals[t].reshape(1, 600, 1664)).abs().mean((1, 2)).cpu()
                    )
            scores.append((z[:valid] - goal).abs().mean((1, 2)).cpu())
            if trace:
                features.append(torch.stack(trace, 1))
            if costs:
                step_scores.append(torch.stack(costs, 1))
        return dict(
            features=torch.cat(features) if features else None,
            scores=torch.cat(scores),
            step_scores=torch.cat(step_scores) if step_scores else None,
        )


class RoboCasaTeacher(DroidTeacher):
    @property
    def action_repeat(self):
        return 2

    def __init__(self, backend, clip, mode="planning", batch=8, prefix_index=0):
        from app.robo_jepa.embodiment_preprocessing import get_action_preprocessor

        self.backend = backend
        self.mode = "planning"
        self.batch = batch
        self.pad_batch = True
        self.position = prefix_index + 1
        video = clip["features"].cuda()
        if backend.wm.encoder_layernorm:
            video = F.layer_norm(video, (video.shape[-1],))
        self.video = video.reshape(1, video.shape[1], 600, 1664).float()
        self.embodiment_name = clip["embodiment"][0]
        self.embodiment_ids = torch.tensor(
            [[embodiment_id(backend.wm, self.embodiment_name)]], device="cuda"
        )
        self.view_map = clip["view_list"].cuda()
        self.prefix = backend.empty_cache(1)
        self.native_state = clip["native_state"][:, prefix_index + 1].cuda().float()
        self.action_preprocess = get_action_preprocessor(self.embodiment_name)
        for t in range(prefix_index + 1):
            if self.embodiment_name == "franka_omron_state_delta":
                aa = F.pad(clip["native_state_delta"][:, t].cuda().float(), (0, 50))
                ss = F.pad(clip["native_state"][:, t].cuda().float(), (0, 50))
            else:
                aa = F.pad(clip["native_commands"][:, t].cuda().float(), (0, 16))
                ss = torch.zeros_like(aa)
            _, self.prefix = backend.step(
                self.video[:, t], aa, ss, self.prefix, t, self.view_map, self.embodiment_ids
            )
        current = self.video[:, prefix_index + 1]
        self.case = dict(
            prev=self.video[:, prefix_index],
            cur=current,
            goal=current,
            state=clip["state"][:, prefix_index + 1].cuda().float(),
            previous_state=clip["state"][:, prefix_index].cuda().float(),
            previous_action=clip["action"][:, prefix_index].cuda().float(),
            view_map=self.view_map,
            embodiment_ids=self.embodiment_ids,
        )
        self.prefix_calls = prefix_index + 1
        self.goals = None

    def prepare_inputs(self, actions):
        aa = self.action_preprocess(actions, 64)
        if self.embodiment_name == "franka_omron_state_delta":
            initial = F.pad(self.native_state, (0, 50))[:, None].expand(
                len(actions), len(actions[0]), -1
            )
            prior = torch.cat([torch.zeros_like(aa[:, :1]), aa[:, :-1].cumsum(1)], 1)
            ss = initial + prior
        else:
            ss = torch.zeros_like(aa)
        return aa, ss


def extract_basis(probes, reference, selected, rank=16):
    delta = probes[selected].float().flatten(1) - reference.float().flatten()
    values, vectors = torch.linalg.eigh(delta @ delta.T / delta.shape[-1])
    values = values.flip(0).clamp_min(1e-10)
    vectors = vectors.flip(1)
    sv = (values[:rank] * delta.shape[-1]).sqrt()
    basis = ((vectors[:, :rank].T @ delta) / sv[:, None]).to(torch.bfloat16)
    return dict(
        selected=torch.as_tensor(selected, device=delta.device),
        basis=basis,
        coefficients=vectors[:, :rank] * sv,
    )


def pose_summary(obs):
    native = np.asarray(obs["proprio_robocasa"])
    world = np.asarray(obs["pose"])
    relative = Rotation.from_quat(native[3:7]).inv() * Rotation.from_euler("xyz", world[3:6])
    return np.concatenate(
        [native[7:10], relative.as_euler("xyz"), np.clip([1 - native[13] / 0.04], 0, 1)]
    ).astype(np.float32)


class OnlineTeacher(RoboCasaTeacher):
    def __init__(self, backend, observations, features, goal, embodiment):
        from app.robo_jepa.embodiment_preprocessing import get_action_preprocessor
        from app.robo_jepa.world_model import poses_to_diffs

        self.backend = backend
        self.mode = "planning"
        self.batch = 16
        self.pad_batch = True
        self.position = len(features) - 1
        self.embodiment_name = embodiment
        self.view_map = torch.tensor([[0, 2]], device="cuda")
        self.embodiment_ids = torch.tensor([[embodiment_id(backend.wm, embodiment)]], device="cuda")
        self.action_preprocess = get_action_preprocessor(embodiment)
        native = torch.as_tensor(
            np.stack([o["proprio_robocasa"] for o in observations]), device="cuda"
        ).float()
        poses = torch.as_tensor(np.stack([o["pose"] for o in observations]), device="cuda").float()
        self.native_state = native[-1:]
        self.initial_legacy_pose = poses[-1:]
        self.prefix = backend.empty_cache(1)
        if len(features) > 1:
            raw = (
                (native[1:] - native[:-1])
                if embodiment.endswith("state_delta")
                else poses_to_diffs(poses.cpu()).cuda()
            )
            aa = self.action_preprocess(raw[None], 64)
            states = (
                F.pad(native, (0, 50))
                if embodiment.endswith("state_delta")
                else F.pad(poses, (0, 57))
            )
            for t in range(len(features) - 1):
                _, self.prefix = backend.step(
                    features[t],
                    aa[:, t],
                    states[t : t + 1],
                    self.prefix,
                    t,
                    self.view_map,
                    self.embodiment_ids,
                )
        self.case = dict(
            prev=features[0],
            cur=features[-1],
            goal=goal,
            state=torch.as_tensor(pose_summary(observations[-1]), device="cuda")[None],
        )
        self.prefix_calls = len(features) - 1
        self.goals = None

    def prepare_inputs(self, actions):
        aa, ss = super().prepare_inputs(actions)
        if not self.embodiment_name.endswith("state_delta"):
            # Released policy_client supplies the observed legacy pose on the
            # first imagined step; compute_new_pose makes later states zero.
            ss[:, 0] = F.pad(self.initial_legacy_pose, (0, 57)).expand(len(actions), -1)
        return aa, ss


class FastTeacher:
    """Same native step; retain requested features on GPU and bucket small tails."""

    def __init__(self, source, batch=16):
        self.source = source
        self.backend = source.backend
        self.case = source.case
        self.batch = batch
        self.logical_actions = 0
        self.physical_actions = 0
        self.batch_histogram = {}

    @torch.inference_mode()
    def run(
        self,
        actions,
        coords=None,
        full=False,
        target=None,
        terminal_only=False,
        feature_dtype=torch.bfloat16,
    ):
        assert target is None
        actions = torch.as_tensor(actions, device="cuda").float()
        n, h, _ = actions.shape
        aa, ss, repeat = imagined_inputs(self.source, actions)
        result = []
        scores = []
        for lo in range(0, n, self.batch):
            hi = min(n, lo + self.batch)
            valid = hi - lo
            bucket = next(b for b in sorted({1, 4, 8, self.batch}) if b >= valid)
            ba, bs = aa[lo:hi], ss[lo:hi]
            if valid < bucket:
                ba = torch.cat([ba, ba[-1:].expand(bucket - valid, -1, -1)])
                bs = torch.cat([bs, bs[-1:].expand(bucket - valid, -1, -1)])
            cache = tuple(
                x.expand(-1, bucket, -1, -1, -1, -1).contiguous() for x in self.source.prefix
            )
            z = self.case["cur"].expand(bucket, -1, -1)
            trace = []
            for sub in range(h * repeat):
                z, cache = self.backend.step(
                    z,
                    ba[:, sub],
                    bs[:, sub],
                    cache,
                    self.source.position + sub,
                    self.source.view_map.expand(bucket, -1),
                    self.source.embodiment_ids.expand(bucket, -1),
                )
                if (sub + 1) % repeat:
                    continue
                t = sub // repeat
                if not terminal_only or t == h - 1:
                    if full:
                        trace.append(z[:valid].to(feature_dtype))
                    elif coords is not None:
                        trace.append(z[:valid].flatten(1)[:, coords])
            scores.append((z[:valid] - self.case["goal"].reshape(1, 600, 1664)).abs().mean((1, 2)))
            if trace:
                result.append(torch.stack(trace, 1))
            self.logical_actions += valid
            self.physical_actions += bucket
            self.batch_histogram[bucket] = self.batch_histogram.get(bucket, 0) + 1
        return dict(features=torch.cat(result) if result else None, scores=torch.cat(scores))
