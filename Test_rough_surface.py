import numpy as np
import matplotlib.pyplot as plt
import trimesh
from roughSynth import fractal
from roughSynth.facets import gen_normals

def construct_vertices_and_faces(x, y, A):
    M, N = A.shape
    assert len(y) == M, "Incorrect dims"
    assert len(x) == N, "Incorrect dims"

    X, Y = np.meshgrid(x, y)

    vertices = np.column_stack([
        X.ravel(),
        Y.ravel(),
        A.ravel()
    ])

    faces = []
    for i in range(M - 1):
        for j in range(N - 1):
            v0 = i * N + j
            v1 = v0 + 1
            v2 = v0 + N
            v3 = v2 + 1

            faces.append([v0, v1, v3])
            faces.append([v0, v3, v2])

    faces = np.array(faces)
    return vertices, faces

def export_stl_file(vertices, faces, fname):
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    #mesh.show()
    mesh.export(f"{fname}.stl")
    return

def generate_surface_heights():
    H = 0.3985               # Hurst exponent
    R = 1.0                  # dimensionless embedding parameter
    N = 200                  # samples/pixels per side
    M = N

    L_phys = 4100.0          # physical size of surface             [m]
    dx_phys = L_phys / N     # physical sample spacing              [m]

    L_rms = 10e3             # RMS height profile length            [m]
    h_rms = 5.0              # desired RMS height at profile length [m]

    # find the unit scale (1 meter) RMS height
    eps_0 = h_rms * ((1 / L_rms) ** H)

    # generate surface
    # NOTE: because of how the surface is generated the function always produces
    #       2 surfaces. we output both, just in case as one can be voided later.
    # xs/ys describe the x/y grid as 1d arrays
    f1, f2, xs, ys = fractal(N, M, R, H, L_phys, eps=h_rms, baseline=L_rms)
    return f1, xs, ys

def run_example():
    # Surface parameters
    H = 0.3985               # Hurst exponent
    R = 1.0                  # dimensionless embedding parameter
    N = 410                  # samples/pixels per side
    M = N

    L_phys = 4100.0          # physical size of surface             [m]
    dx_phys = L_phys / N     # physical sample spacing              [m]

    L_rms = 10e3             # RMS height profile length            [m]
    h_rms = 5.0              # desired RMS height at profile length [m]

    # find the unit scale (1 meter) RMS height
    eps_0 = h_rms * ((1 / L_rms) ** H)

    # generate surface
    # NOTE: because of how the surface is generated the function always produces
    #       2 surfaces. we output both, just in case as one can be voided later.
    # xs/ys describe the x/y grid as 1d arrays
    f1, f2, xs, ys = fractal(N, M, R, H, L_phys, eps=h_rms, baseline=L_rms)

    # plot
    extent=[xs[0], xs[-1], ys[0], ys[-1]]

    fig, ax = plt.subplots(1, 2, figsize=(15, 7))

    im1 = ax[0].imshow(f1, origin="lower", extent=extent, aspect="equal", cmap="bone")
    fig.colorbar(im1, ax=ax[0], label="Height [m]")

    im2 = ax[1].imshow(f2, origin="lower", extent=extent, aspect="equal", cmap="bone")
    fig.colorbar(im2, ax=ax[1], label="Height [m]")

    for a in ax: a.set_xlabel("x [m]")
    for a in ax: a.set_ylabel("y [m]")

    plt.suptitle(
        f"Synthetic self-affine surfaces: "
        f"H={H}, RMS={h_rms} m"
    )

    plt.tight_layout()

    plt.show()
    return

def main():
    f, x, y = generate_surface_heights()
    vertices, faces = construct_vertices_and_faces(x, y, f)
    print(f'# of vertices = {vertices.shape[0]}')
    print(f'# of faces = {faces.shape[0]}')
    export_stl_file(vertices, faces, 'test1')
    return

if __name__ == "__main__":
    main()
