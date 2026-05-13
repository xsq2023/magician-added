import argparse
import json
import os
import time

import numpy as np
import torch

from macarons.utility.CustomGeometry import get_spherical_coords
from macarons.utility.macarons_utils import *


dir_path = os.path.abspath(os.path.dirname(__file__))
configs_dir = os.path.join(dir_path, "./configs/data")


def find_mesh_path(scene_path):
    for file_name in sorted(os.listdir(scene_path)):
        if file_name.endswith(".obj"):
            return os.path.join(scene_path, file_name)
    raise FileNotFoundError(f"No .obj mesh found in {scene_path}")


def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_obj_vertices(mesh_path):
    vertices = []
    with open(mesh_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                _, x, y, z, *_ = line.split()
                vertices.append([float(x), float(y), float(z)])

    if len(vertices) == 0:
        raise ValueError(f"No vertex data found in {mesh_path}")

    return np.asarray(vertices, dtype=np.float32)


def compute_scene_bounds(vertices, trim_quantile=0.0):
    trim_quantile = float(trim_quantile)
    if trim_quantile > 0.0:
        trim_quantile = min(trim_quantile, 0.49)
        x_min = np.quantile(vertices, trim_quantile, axis=0)
        x_max = np.quantile(vertices, 1.0 - trim_quantile, axis=0)
    else:
        x_min = vertices.min(axis=0)
        x_max = vertices.max(axis=0)

    return x_min.astype(np.float32), x_max.astype(np.float32)


def get_scene_extent(x_min, x_max):
    return np.maximum(np.asarray(x_max, dtype=np.float32) - np.asarray(x_min, dtype=np.float32), 1e-6)


def compute_counts_from_reference(extents, base_step_sizes, target_total, min_count=2):
    counts = np.maximum(min_count, np.round(extents / np.maximum(base_step_sizes, 1e-6))).astype(int)
    current_total = int(np.prod(counts))

    if target_total is not None and current_total > 0:
        scale = np.power(current_total / max(float(target_total), 1.0), 1.0 / len(counts))
        counts = np.maximum(min_count, np.round(extents / np.maximum(base_step_sizes * scale, 1e-6))).astype(int)

    return counts.astype(int)


def maybe_snap_bounds(x_min, x_max, step):
    if step is None or step <= 0:
        return x_min, x_max

    step = float(step)
    x_min = np.floor(np.asarray(x_min) / step) * step
    x_max = np.ceil(np.asarray(x_max) / step) * step
    return x_min.astype(np.float32), x_max.astype(np.float32)


def load_reference_templates(data_path, exclude_scene_name=None):
    templates = []
    for scene_name in sorted(os.listdir(data_path)):
        if scene_name == exclude_scene_name:
            continue

        scene_path = os.path.join(data_path, scene_name)
        settings_path = os.path.join(scene_path, "settings.json")
        if not os.path.isdir(scene_path) or not os.path.exists(settings_path):
            continue

        settings_dict = ensure_settings_dict(json.load(open(settings_path, "r")))
        scene_settings = settings_dict["scene"]
        camera_settings = settings_dict["camera"]

        scene_min = np.asarray(scene_settings["x_min"], dtype=np.float32)
        scene_max = np.asarray(scene_settings["x_max"], dtype=np.float32)
        camera_min = np.asarray(camera_settings["x_min"], dtype=np.float32)
        camera_max = np.asarray(camera_settings["x_max"], dtype=np.float32)

        scene_ext = get_scene_extent(scene_min, scene_max)
        camera_ext = get_scene_extent(camera_min, camera_max)
        shape = scene_ext / scene_ext.max()

        templates.append(
            {
                "scene_name": scene_name,
                "scene_ext": scene_ext,
                "shape": shape,
                "grid_counts": np.asarray(
                    [scene_settings["grid_l"], scene_settings["grid_w"], scene_settings["grid_h"]],
                    dtype=np.int32,
                ),
                "cell_sizes": scene_ext
                / np.asarray(
                    [scene_settings["grid_l"], scene_settings["grid_w"], scene_settings["grid_h"]],
                    dtype=np.float32,
                ),
                "camera_margin_min": camera_min - scene_min,
                "camera_margin_max": camera_max - scene_max,
                "camera_ext": camera_ext,
                "pose_counts": np.asarray(
                    [camera_settings["pose_l"], camera_settings["pose_w"], camera_settings["pose_h"]],
                    dtype=np.int32,
                ),
                "pose_sizes": camera_ext
                / np.asarray(
                    [camera_settings["pose_l"], camera_settings["pose_w"], camera_settings["pose_h"]],
                    dtype=np.float32,
                ),
                "pose_n_theta": int(camera_settings["pose_n_theta"]),
                "pose_n_azim": int(camera_settings["pose_n_azim"]),
                "contrast_factor": float(camera_settings.get("contrast_factor", 1.0)),
            }
        )

    return templates


def select_reference_template(scene_ext, templates, explicit_scene_name=None):
    if len(templates) == 0:
        return None

    if explicit_scene_name:
        for template in templates:
            if template["scene_name"] == explicit_scene_name:
                return template
        raise ValueError(f"Reference scene '{explicit_scene_name}' was not found under the dataset path.")

    scene_shape = scene_ext / scene_ext.max()
    best_template = None
    best_score = None

    for template in templates:
        shape_score = np.linalg.norm(scene_shape - template["shape"])
        scale_score = abs(np.log(scene_ext.max() / template["scene_ext"].max()))
        score = shape_score + 0.1 * scale_score
        if best_score is None or score < best_score:
            best_score = score
            best_template = template

    return best_template


def auto_compute_settings_from_bounds(x_min, x_max, n_cell_max=100, n_pose_max=200, pose_n_theta=5, pose_n_azim=10):
    scene_settings = {}
    scene_settings["x_min"] = np.asarray(x_min, dtype=np.float32).tolist()
    scene_settings["x_max"] = np.asarray(x_max, dtype=np.float32).tolist()

    s_l = scene_settings["x_max"][0] - scene_settings["x_min"][0]
    s_w = scene_settings["x_max"][1] - scene_settings["x_min"][1]
    s_h = scene_settings["x_max"][2] - scene_settings["x_min"][2]

    perfect_cell_size = np.power((s_l * s_w * s_h) / n_cell_max, 1.0 / 3.0) * np.ones(3)
    iso_cell_size = np.array([s_l, s_w, s_h]) / np.power(n_cell_max, 1.0 / 3.0)
    cell_size = (perfect_cell_size + iso_cell_size) * 0.5

    scene_settings["grid_l"] = int(np.ceil(s_l / cell_size[0]))
    scene_settings["grid_w"] = int(np.ceil(s_w / cell_size[1]))
    scene_settings["grid_h"] = int(np.ceil(s_h / cell_size[2]))
    scene_settings["cell_capacity"] = 1000
    scene_settings["cell_resolution"] = 0.05
    scene_settings["visibility_ratio"] = 1.0

    camera_settings = {}
    camera_settings["x_min"] = [
        1.1 * scene_settings["x_min"][0],
        1.1 * scene_settings["x_min"][1],
        1.1 * scene_settings["x_min"][2],
    ]
    camera_settings["x_max"] = [
        1.1 * scene_settings["x_max"][0],
        1.1 * scene_settings["x_max"][1],
        1.1 * scene_settings["x_max"][2],
    ]

    p_l = camera_settings["x_max"][0] - camera_settings["x_min"][0]
    p_w = camera_settings["x_max"][1] - camera_settings["x_min"][1]
    p_h = camera_settings["x_max"][2] - camera_settings["x_min"][2]

    perfect_pose_size = np.power((p_l * p_w * p_h) / n_pose_max, 1.0 / 3.0) * np.ones(3)
    iso_pose_size = np.array([p_l, p_w, p_h]) / np.power(n_pose_max, 1.0 / 3.0)
    pose_size = (perfect_pose_size + iso_pose_size) * 0.5

    camera_settings["pose_l"] = int(np.ceil(p_l / pose_size[0]))
    camera_settings["pose_w"] = int(np.ceil(p_w / pose_size[1]))
    camera_settings["pose_h"] = int(np.ceil(p_h / pose_size[2]))
    camera_settings["pose_n_theta"] = pose_n_theta
    camera_settings["pose_n_azim"] = pose_n_azim
    camera_settings["start_positions"] = [[0, 0, 0, 0, 0]]
    camera_settings["contrast_factor"] = 1.0

    return {"scene": scene_settings, "camera": camera_settings}


def auto_compute_settings_from_template(x_min, x_max, template, params):
    scene_ext = get_scene_extent(x_min, x_max)
    scene_grid = compute_counts_from_reference(
        extents=scene_ext,
        base_step_sizes=template["cell_sizes"],
        target_total=int(np.prod(template["grid_counts"])),
        min_count=2,
    )

    scale = float(np.median(scene_ext / np.maximum(template["scene_ext"], 1e-6)))
    camera_min = np.asarray(x_min, dtype=np.float32) + template["camera_margin_min"] * scale
    camera_max = np.asarray(x_max, dtype=np.float32) + template["camera_margin_max"] * scale
    camera_min, camera_max = maybe_snap_bounds(
        camera_min, camera_max, getattr(params, "camera_bound_step", 0.0)
    )

    camera_ext = get_scene_extent(camera_min, camera_max)
    pose_grid = compute_counts_from_reference(
        extents=camera_ext,
        base_step_sizes=template["pose_sizes"],
        target_total=int(np.prod(template["pose_counts"])),
        min_count=2,
    )

    return {
        "scene": {
            "x_min": np.asarray(x_min, dtype=np.float32).tolist(),
            "x_max": np.asarray(x_max, dtype=np.float32).tolist(),
            "grid_l": int(scene_grid[0]),
            "grid_w": int(scene_grid[1]),
            "grid_h": int(scene_grid[2]),
            "cell_capacity": 1000,
            "cell_resolution": 0.05,
            "visibility_ratio": 1.0,
        },
        "camera": {
            "x_min": camera_min.tolist(),
            "x_max": camera_max.tolist(),
            "pose_l": int(pose_grid[0]),
            "pose_w": int(pose_grid[1]),
            "pose_h": int(pose_grid[2]),
            "pose_n_theta": int(template["pose_n_theta"]),
            "pose_n_azim": int(template["pose_n_azim"]),
            "start_positions": [[0, 0, 0, 0, 0]],
            "contrast_factor": float(template["contrast_factor"]),
        },
    }


def auto_compute_settings_dict(mesh_path, params, exclude_scene_name=None):
    vertices = load_obj_vertices(mesh_path)
    x_min, x_max = compute_scene_bounds(vertices, trim_quantile=getattr(params, "bbox_trim_quantile", 0.0))
    scene_ext = get_scene_extent(x_min, x_max)

    use_templates = getattr(params, "follow_reference_templates", True)
    explicit_template_name = getattr(params, "reference_scene", "")
    if use_templates:
        templates = load_reference_templates(params.data_path, exclude_scene_name=exclude_scene_name)
        template = select_reference_template(scene_ext, templates, explicit_scene_name=explicit_template_name or None)
        if template is not None:
            print(f"Using reference template: {template['scene_name']}")
            return auto_compute_settings_from_template(x_min, x_max, template, params)

    return auto_compute_settings_from_bounds(
        x_min=x_min,
        x_max=x_max,
        n_cell_max=params.n_cell_max,
        n_pose_max=params.n_pose_max,
        pose_n_theta=params.pose_n_theta,
        pose_n_azim=params.pose_n_azim,
    )


def ensure_settings_dict(settings_dict):
    settings_dict.setdefault("scene", {})
    settings_dict.setdefault("camera", {})

    scene_settings = settings_dict["scene"]
    camera_settings = settings_dict["camera"]

    scene_settings.setdefault("visibility_ratio", 1.0)
    camera_settings.setdefault("contrast_factor", 1.0)
    camera_settings.setdefault("start_positions", [[0, 0, 0, 0, 0]])

    if "pose_n_theta" not in camera_settings and "pose_n_elev" in camera_settings:
        camera_settings["pose_n_theta"] = camera_settings["pose_n_elev"]

    return settings_dict


def get_renderer(image_height, image_width, ambient_light_intensity, cameras, device, cull_backfaces=False):
    raster_settings = RasterizationSettings(
        image_size=(image_height, image_width),
        max_faces_per_bin=200000,
        bin_size=0,
        blur_radius=0.0,
        faces_per_pixel=1,
        cull_backfaces=cull_backfaces,
    )

    lights = AmbientLights(
        ambient_color=((ambient_light_intensity, ambient_light_intensity, ambient_light_intensity),),
        device=device,
    )

    return MeshRendererWithFragments(
        rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster_settings),
        shader=SoftPhongShader(device=device, cameras=cameras, lights=lights),
    )


def get_position_indices(camera):
    return torch.cartesian_prod(
        torch.arange(0, camera.pose_l, device=camera.device),
        torch.arange(0, camera.pose_w, device=camera.device),
        torch.arange(0, camera.pose_h, device=camera.device),
    ).long()


def angular_distance_deg(a, b):
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def get_desired_view_angles(camera, position_idx, scene_center):
    pose_idx = torch.cat((position_idx.long(), torch.zeros(2, device=camera.device).long()), dim=0)
    pose, _ = camera.get_pose_from_idx(pose_idx)
    X_cam = pose[:3].view(1, 3)
    ray = scene_center.view(1, 3) - X_cam
    ray_norm = torch.linalg.norm(ray, dim=-1, keepdim=True).clamp_min(1e-8)
    ray = ray / ray_norm

    spherical_vector = -ray
    _, elev_s, azim_s = get_spherical_coords(spherical_vector)

    desired_elev = float((-elev_s[0] * 180.0 / np.pi).item())
    desired_azim = float((azim_s[0] * 180.0 / np.pi - 180.0).item() % 360.0)
    return desired_elev, desired_azim


def get_ordered_orientation_indices(camera, desired_elev, desired_azim):
    theta_values = [
        -90.0 + 180.0 * (1 + i_theta) / (camera.pose_n_elev + 1)
        for i_theta in range(camera.pose_n_elev)
    ]
    azim_values = [360.0 * i_azim / camera.pose_n_azim for i_azim in range(camera.pose_n_azim)]

    candidates = []
    for i_theta, theta_value in enumerate(theta_values):
        elev_cost = abs(theta_value - desired_elev)
        for i_azim, azim_value in enumerate(azim_values):
            azim_cost = angular_distance_deg(azim_value, desired_azim)
            candidates.append((elev_cost + azim_cost / 180.0, i_theta, i_azim))

    candidates.sort(key=lambda item: item[0])
    return [(i_theta, i_azim) for _, i_theta, i_azim in candidates]


def find_non_empty_pose(camera, mesh, position_idx, desired_elev, desired_azim):
    for i_theta, i_azim in get_ordered_orientation_indices(camera, desired_elev, desired_azim):
        pose_idx = torch.cat(
            (position_idx.long(), torch.tensor([i_theta, i_azim], device=camera.device).long()), dim=0
        )
        pose, _ = camera.get_pose_from_idx(pose_idx)
        X_cam, V_cam, fov_camera = camera.get_camera_parameters_from_pose(pose)
        if not camera.is_fov_empty(mesh=mesh, fov_camera=fov_camera):
            return pose_idx, X_cam, V_cam, fov_camera
    return None, None, None, None


def evaluate_pose(camera, mesh, renderer, cullback_renderer, fov_camera, gt_surface=None, depth_tolerance=1.0):
    camera.renderer = renderer
    images_front, depth = camera.capture_image(mesh=mesh, fov_camera=fov_camera, save_frame=False)

    camera.renderer = cullback_renderer
    images_back, _ = camera.capture_image(mesh=mesh, fov_camera=fov_camera, save_frame=False)

    diff_images = (images_front - images_back)[..., :3].abs().mean(-1, keepdim=True)
    occupied = diff_images.mean().item() > 1e-3

    visible_mask = None
    if gt_surface is not None and not occupied:
        visible_mask = camera.check_point_visibility_from_depth(
            gt_points=gt_surface,
            fov_camera=fov_camera,
            depth_map=depth[0],
            depth_tolerance=depth_tolerance,
        )

    return occupied, visible_mask


def choose_diverse_start_positions(candidates, n_start_positions, diversity_weight=0.35):
    if len(candidates) == 0:
        return [[0, 0, 0, 0, 0]]

    visible_counts = np.array([candidate["visible_count"] for candidate in candidates], dtype=np.float32)
    xyz = np.stack([candidate["position_xyz"] for candidate in candidates], axis=0)

    max_visible = max(float(visible_counts.max()), 1.0)
    if len(candidates) == 1:
        return [candidates[0]["pose_idx"].tolist()]

    pairwise_dist = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    max_dist = max(float(pairwise_dist.max()), 1.0)

    selected_indices = [int(np.argmax(visible_counts))]
    remaining_indices = [idx for idx in range(len(candidates)) if idx not in selected_indices]

    while remaining_indices and len(selected_indices) < n_start_positions:
        best_idx = None
        best_score = -1.0
        for idx in remaining_indices:
            min_dist = min(pairwise_dist[idx, selected] for selected in selected_indices)
            score = (visible_counts[idx] / max_visible) + diversity_weight * (min_dist / max_dist)
            if score > best_score:
                best_score = score
                best_idx = idx
        selected_indices.append(best_idx)
        remaining_indices.remove(best_idx)

    return [candidates[idx]["pose_idx"].tolist() for idx in selected_indices]


def compute_gt_surface_for_visibility(params, settings, mesh, device):
    gt_scene = Scene(
        x_min=settings.scene.x_min,
        x_max=settings.scene.x_max,
        grid_l=settings.scene.grid_l,
        grid_w=settings.scene.grid_w,
        grid_h=settings.scene.grid_h,
        cell_capacity=params.surface_cell_capacity,
        cell_resolution=params.visibility_surface_resolution * params.scene_scale_factor,
        n_proxy_points=params.n_proxy_points,
        device=device,
        view_state_n_elev=params.view_state_n_elev,
        view_state_n_azim=params.view_state_n_azim,
        feature_dim=1,
        mirrored_scene=False,
        mirrored_axis=None,
    )

    gt_surface, gt_normals = get_scene_gt_surface(
        gt_scene=gt_scene,
        verts=mesh.verts_list()[0],
        faces=mesh.faces_list()[0],
        n_surface_points=params.n_visibility_surface_points,
        return_colors=False,
    )
    return gt_surface


def preprocess_scene(params, scene_name, renderer, cullback_renderer, device):
    scene_path = os.path.join(params.data_path, scene_name)
    settings_path = os.path.join(scene_path, "settings.json")
    mesh_path = find_mesh_path(scene_path)

    with open(settings_path, "r") as f:
        settings_dict = ensure_settings_dict(json.load(f))

    settings = Settings(settings_dict, device, params.scene_scale_factor)
    mesh = load_scene(mesh_path, params.scene_scale_factor, device, mirror=False, mirrored_axis=None)

    gt_surface = None
    if params.compute_visibility_ratio or params.generate_start_positions:
        gt_surface = compute_gt_surface_for_visibility(params, settings, mesh, device)

    camera = Camera(
        x_min=settings.camera.x_min,
        x_max=settings.camera.x_max,
        pose_l=settings.camera.pose_l,
        pose_w=settings.camera.pose_w,
        pose_h=settings.camera.pose_h,
        pose_n_elev=settings.camera.pose_n_elev,
        pose_n_azim=settings.camera.pose_n_azim,
        n_interpolation_steps=1,
        zfar=params.zfar,
        renderer=renderer,
        device=device,
        contrast_factor=settings.camera.contrast_factor,
        gathering_factor=params.gathering_factor,
        occupied_pose_data=None,
        save_dir_path=None,
        mirrored_scene=False,
        mirrored_axis=None,
    )

    scene_center = 0.5 * (settings.scene.x_min + settings.scene.x_max)
    position_indices = get_position_indices(camera)
    occupied_pose = torch.zeros(len(position_indices), dtype=torch.bool, device=device)

    visible_union = None
    if gt_surface is not None:
        visible_union = torch.zeros(len(gt_surface), dtype=torch.bool, device=device)

    start_candidates = []

    for idx, position_idx in enumerate(position_indices):
        desired_elev, desired_azim = get_desired_view_angles(camera, position_idx, scene_center)
        pose_idx, X_cam, _, fov_camera = find_non_empty_pose(camera, mesh, position_idx, desired_elev, desired_azim)

        if pose_idx is None:
            continue

        is_occupied, visible_mask = evaluate_pose(
            camera=camera,
            mesh=mesh,
            renderer=renderer,
            cullback_renderer=cullback_renderer,
            fov_camera=fov_camera,
            gt_surface=gt_surface,
            depth_tolerance=params.visibility_depth_tolerance,
        )

        occupied_pose[idx] = is_occupied

        if visible_mask is not None and not is_occupied:
            visible_union |= visible_mask
            start_candidates.append(
                {
                    "pose_idx": pose_idx.detach().cpu().long(),
                    "position_xyz": X_cam.view(-1).detach().cpu().numpy(),
                    "visible_count": int(visible_mask.sum().item()),
                }
            )

    if params.compute_occupied_poses:
        occupied_pose_path = os.path.join(scene_path, "occupied_pose.pt")
        torch.save({"X_idx": position_indices.detach().cpu(), "occupied": occupied_pose.detach().cpu()}, occupied_pose_path)
        print(f"Saved occupied poses to {occupied_pose_path}")

    settings_updated = False
    if params.compute_visibility_ratio and visible_union is not None and len(visible_union) > 0:
        visibility_ratio = float(visible_union.float().mean().item())
        settings_dict["scene"]["visibility_ratio"] = visibility_ratio
        settings_updated = True
        print(f"{scene_name}: visibility_ratio={visibility_ratio:.4f}")

    if params.generate_start_positions:
        start_positions = choose_diverse_start_positions(start_candidates, params.n_start_positions)
        settings_dict["camera"]["start_positions"] = start_positions
        settings_updated = True
        print(f"{scene_name}: selected {len(start_positions)} start positions")

    if settings_updated:
        save_json(settings_path, settings_dict)
        print(f"Updated settings at {settings_path}")


def main(params):
    if len(params.scenes) == 0:
        raise ValueError("Config field 'scenes' must contain at least one scene directory name.")

    device = setup_device(params)

    for scene_name in params.scenes:
        scene_path = os.path.join(params.data_path, scene_name)
        settings_path = os.path.join(scene_path, "settings.json")
        mesh_path = find_mesh_path(scene_path)

        should_save = False
        if os.path.exists(settings_path):
            with open(settings_path, "r") as f:
                settings_dict = ensure_settings_dict(json.load(f))
            if params.update_existing_settings:
                should_save = True
        else:
            if not params.compute_settings:
                raise FileNotFoundError(
                    f"Missing settings.json for {scene_name}. Enable compute_settings or create it manually."
                )
            settings_dict = auto_compute_settings_dict(
                mesh_path=mesh_path,
                params=params,
                exclude_scene_name=scene_name,
            )
            should_save = True

        if should_save:
            save_json(settings_path, settings_dict)
            print(f"Saved settings to {settings_path}")

    if not (params.compute_occupied_poses or params.compute_visibility_ratio or params.generate_start_positions):
        print("Nothing to compute after settings generation. Done.")
        return

    n_camera = 1
    R, T = look_at_view_transform([10 * params.scene_scale_factor] * n_camera, [30] * n_camera, [260] * n_camera)
    fov_camera = FoVPerspectiveCameras(R=R, T=T, zfar=params.zfar, device=device)

    renderer = get_renderer(
        image_height=params.image_height,
        image_width=params.image_width,
        ambient_light_intensity=params.ambient_light_intensity,
        cameras=fov_camera,
        device=device,
    )
    cullback_renderer = get_renderer(
        image_height=params.image_height,
        image_width=params.image_width,
        ambient_light_intensity=params.ambient_light_intensity,
        cameras=fov_camera,
        device=device,
        cull_backfaces=True,
    )

    for scene_name in params.scenes:
        print(f"\nScene name: {scene_name}")
        print("-------------------------------------")
        preprocess_scene(
            params=params,
            scene_name=scene_name,
            renderer=renderer,
            cullback_renderer=cullback_renderer,
            device=device,
        )
        torch.cuda.empty_cache()


if __name__ == "__main__":
    t0 = time.time()

    parser = argparse.ArgumentParser(
        description="Generate settings.json, occupied_pose.pt and optional visibility metadata for MAGICIAN scenes."
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        help='Config file name inside "configs/data/". Default is "generate_scene_data_config.json".',
    )
    args = parser.parse_args()

    json_name = args.config or "generate_scene_data_config.json"
    json_path = os.path.join(configs_dir, json_name)

    print("Using config file:")
    print(json_name)

    params = load_params(json_path)
    main(params)
    print("Generation finished after", time.time() - t0, "seconds.")
