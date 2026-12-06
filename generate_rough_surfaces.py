from pathlib import Path
from time import perf_counter
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay
import trimesh
from roughSynth import fractal

def discretize_fresnel_disk(h, wavelength, dx):
    a = fresnel_zone(h, wavelength)
    spacing = 2 * int(np.ceil(a / dx))
    x = (np.arange(spacing) - (spacing - 1) / 2) * dx
    X, Y = np.meshgrid(x, x)
    inside = X**2 + Y**2 <= a**2
    return X, Y, inside

def fresnel_zone(h, wavelength):
    return np.sqrt((wavelength * h) / 2)

def construct_fresnel_zone_surface(wavelength, h, dx):
    # h in meters
    H = 0.3
    sigma = 0.3
    X, Y, inside = discretize_fresnel_disk(h, wavelength, dx)
    #print(X.shape)
    #print(inside.shape)
    x = X[inside]
    y = Y[inside]
    m = X.shape[0]
    z1, z2, x0, y0 = fractal(2*m, 2*m, 2, H, m*dx)
    z = z1 * (m * dx / wavelength)**H
    z = sigma * z[inside]
    return z, x, y

def construct_vertices_and_faces(x, y, A):
    # x is a length N array of x coordinates
    # y is a length N array of y coordinates
    # A is a length N array of surface heights
    vertices = np.column_stack((x, y, A))
    points = np.column_stack((x, y))
    tri = Delaunay(points)
    faces = tri.simplices
    return vertices, faces

def export_stl_file(vertices, faces, fname):
    output_path = Path(__file__).resolve().parent / "stl_files" / f"{fname}.stl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    mesh.export(str(output_path))
    return

def generate_realizations(N, H, sigma, h, wavelength, dx, seed, dir_name):
    # generates 2*N realizations of the surface
    # h in meters
    np.random.seed(seed)
    X, Y, inside = discretize_fresnel_disk(h, wavelength, dx)
    #print(X.shape)
    #print(inside.shape)
    x = X[inside]
    y = Y[inside]
    m = X.shape[0]
    f_idx = 0
    for idx in range(N):
        z1, z2, x0, y0 = fractal(2*m, 2*m, 2, H, m*dx)
        for z in (z1, z2):
            z = z * (m * dx / wavelength)**H
            z = sigma * z[inside]
            vertices, faces = construct_vertices_and_faces(x, y, z)
            file_name = f'{dir_name}/idx_{f_idx}'
            export_stl_file(vertices, faces, file_name)
            f_idx += 1
    
    return

def main():
    c = 3e8
    wavelength = 10
    freq = c / wavelength
    dx = wavelength / 4
    H = 0.3
    sigmas_lambda = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35])
    h_lambda = 2000
    h = h_lambda*wavelength
    seed = 31
    N = 50
    print(f'frequency = {freq:.4e} Hz')
    start = perf_counter()
    for sigma_lambda in sigmas_lambda:
        dir_name = f'H_{H}_sigma_{sigma_lambda}_h_{h_lambda}_seed_{seed}'.replace('.', 'p')
        if sigma_lambda == 0:
            generate_realizations(1, H, sigma_lambda*wavelength, h, wavelength, dx, seed, dir_name)
        else:
            generate_realizations(N, H, sigma_lambda*wavelength, h, wavelength, dx, seed, dir_name)

        print(f'Completed realizations for sigma_lambda = {sigma_lambda}')

    elapsed = perf_counter() - start
    print(f'generated {2 * N * len(sigmas_lambda)} realizations in {elapsed:.2f} seconds')
    return

if __name__ == "__main__":
    main()
