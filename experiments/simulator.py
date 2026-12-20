"""Two-view, paired RoboCasa task initialization."""

import hashlib

import numpy as np


def environment(task, scene, seed):
    # Import both task modules before creating the environment so RoboCasa
    # can resolve these task names through its registry.
    import robots.robocasa.object_push_kitchen  # noqa: F401
    import robots.robocasa.object_reach_kitchen  # noqa: F401

    split = "target"
    from robots.robocasa.blocking_robot_env import (
        ObjectPushBlockingRoboCasaEnv,
        ObjectReachBlockingRoboCasaEnv,
        ObstacleReachBlockingRoboCasaEnv,
        ReachBlockingRoboCasaEnv,
    )
    from robots.robocasa.robot_env import RoboCasaEnv

    width, height = 640, 480
    common = dict(
        camera_names=["robot0_agentview_left", "robot0_eye_in_hand"],
        camera_width=width,
        camera_height=height,
        robot="PandaOmron",
        chunk_size=4,
        wm_embodiment="franka_omron_state_delta",
        seed=scene,
        kitchen_split=split,
    )
    if task in ["Reach", "ObstacleReach"]:
        lower, upper = (0.25, 0.35) if task == "Reach" else (0.25, 0.50)
        settings = dict(
            reach_task_seed=seed,
            reach_min_distance=lower,
            reach_max_distance=upper,
            reach_clear_radius=1.0,
            kitchen_split=split,
        )
        inner = RoboCasaEnv(
            task_name="CloseStandMixerHead",
            reach_task=True,
            **common,
            **{k: v for k, v in settings.items() if k not in common},
        )
        cls = ReachBlockingRoboCasaEnv if task == "Reach" else ObstacleReachBlockingRoboCasaEnv
        return cls(inner, **settings, pos_tol=0.001, max_steps=200)
    if task == "ObjectReach":
        inner = RoboCasaEnv(task_name="ObjectReachKitchen", **common)
        return ObjectReachBlockingRoboCasaEnv(
            inner,
            object_reach_object_name="mug",
            object_reach_task_seed=seed,
            object_reach_min_distance=0.11,
            object_reach_max_pair_distance=0.26,
            object_reach_max_distance=0.15,
            object_reach_clear_radius=1.0,
            object_reach_max_retries=3,
            pos_tol=0.001,
            max_steps=200,
        )
    if task != "ObjectPush":
        raise ValueError(f"Unknown task {task}")
    common["layout_and_style_ids"] = [(scene + 1, scene + 1)]
    inner = RoboCasaEnv(task_name="ObjectPushKitchen", **common)
    return ObjectPushBlockingRoboCasaEnv(
        inner,
        object_push_object_name="flourbag001",
        object_push_task_seed=seed,
        object_push_min_distance=0.10,
        object_push_max_distance=0.15,
        object_push_forward_cone_deg=60,
        object_push_clear_radius=1.0,
        pos_tol=0.001,
        max_steps=200,
    )


def initial_observations(env, args):
    settings = dict(
        seed=args.scene,
        reach_task_seed=args.seed,
        reach_episode_idx=0,
        object_reach_task_seed=args.seed,
        object_reach_object_name="mug",
        object_push_task_seed=args.seed,
        reset_episode_counter=True,
    )
    observed = []
    stages = [("goal_setup", "goal"), ("restore_initial", "init")]

    for stage, mode in stages:
        obs = env.reset(mode=mode, **settings)[0]
        if args.task == "ObjectReach" and obs.get("object_reach_grasp_failed", False):
            raise RuntimeError(
                f"Scripted initial grasp failed before planning: mug, scene {args.scene}, {stage}"
            )
        observed.append(obs)
    goal, current = observed[-2:]
    return current, goal


def obs_digest(obs):
    sha = hashlib.sha256()
    for k in ["pose", "proprio_robocasa", "img_0", "img_1"]:
        sha.update(np.asarray(obs[k]).tobytes())
    return sha.hexdigest()
