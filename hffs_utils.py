import numpy as np

def load_hfss_mono_rcs(f_name):
    _, a, rcs = np.loadtxt(f_name,
                       delimiter=",",
                       skiprows=1,
                       unpack=True)
    a *= 1e-3 # mm to m
    return a, rcs

def load_hffs_rE_theta_far_field(f_name):
    f, phi_i_deg, theta_i_deg, phi_s_deg, theta_s_deg, rEtheta_mag = np.loadtxt(f_name,
                                                                                delimiter=",",
                                                                                skiprows=1,
                                                                                unpack=True)

    return theta_s_deg, rEtheta_mag