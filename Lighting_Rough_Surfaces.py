from pathlib import Path
import numpy as np
import trimesh
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

def load_mesh(f_name):
    mesh = trimesh.load(f_name)
    return mesh

def visualize_mesh(mesh):
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_trisurf(
        mesh.vertices[:, 0], 
        mesh.vertices[:, 1], 
        mesh.vertices[:, 2],
        triangles=mesh.faces,
        cmap='viridis',      # Color map for shading
        edgecolor='none',    # Set to 'k' with linewidth=0.2 to show wireframe edges
        alpha=0.9
    )

    ax.set_box_aspect(mesh.extents.copy())
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    return

def visualize_lit_region(mesh, lit_faces, src_loc=None):
    lit_color = '#F5B342'
    unlit_color = '#4A235A'
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_trisurf(
        mesh.vertices[:, 0], 
        mesh.vertices[:, 1], 
        mesh.vertices[:, 2],
        triangles=mesh.faces,
        shade=False,
        edgecolor='none'    # Set to 'k' with linewidth=0.2 to show wireframe edges
    )

    surf.set_facecolor(np.where(lit_faces, lit_color, unlit_color))

    legend_handles = [
        Patch(facecolor=lit_color, label='Lit'),
        Patch(facecolor=unlit_color, label='Unlit'),
    ]
    if src_loc is not None:
        legend_handles.append(ax.scatter(*src_loc, color='red', s=100, label='Source'))
    ax.legend(handles=legend_handles)

    # Matplotlib normalizes the aspect array in place.
    ax.set_box_aspect(mesh.extents.copy())

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    return

def get_num_triangles(mesh):
    return len(mesh.faces)

def light_surface(mesh, h):
    """Return the directly lit faces, sampling each triangle at its centroid."""
    source_loc = np.array([0, 0, h])
    to_source = source_loc - mesh.triangles_center
    facing = np.einsum('ij,ij->i', mesh.face_normals, to_source) > 0
    facing_indices = np.flatnonzero(facing)
    lit = np.zeros(len(mesh.faces), dtype=bool)
    if facing_indices.size == 0:
        return lit

    directions = -to_source[facing_indices]
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    origins = np.repeat(source_loc[None, :], facing_indices.size, axis=0)
    # The entire mesh can block a ray, including faces that face away from the source.
    first_hits = mesh.ray.intersects_first(ray_origins=origins, ray_directions=directions)
    lit[facing_indices] = first_hits == facing_indices
    return lit

def main():
    fname = 'H_0p3_sigma_0p35_h_2000_seed_31/idx_71'
    wavelength = 10
    h = 2000 * wavelength
    in_path = Path(__file__).resolve().parent / "stl_files" / f"{fname}.stl"
    surface_mesh = load_mesh(in_path)
    #visualize_mesh(surface_mesh)
    n_faces = get_num_triangles(surface_mesh)
    lit = light_surface(surface_mesh, h)
    n_lit_faces = np.sum(lit)
    n_unlit_faces = n_faces - n_lit_faces
    print(f'n_faces = {n_faces}')
    print(f'n_lit_faces = {n_lit_faces}')
    print(f'n_unlit_faces = {n_unlit_faces}')
    #visualize_lit_region(surface_mesh, lit, np.array([0, 0, h]))
    plt.show()
    return

if __name__ == "__main__":
    main()
