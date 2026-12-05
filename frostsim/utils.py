import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from .core import STAR, SPOTS, FLARES, ACTIVE_STAR, FINDflare, _spot_amplitude

def __sample_spot_parameters(spot_type = '0P1E', rng=np.random.default_rng(seed=42)):
    """
    DEPRECATED
    This function samples the spot latitude, longitude and constrast for N_spots.

    Current implementation works for '0P1E' and '1P0E' cases only.

    Parameters
    ----------
    spot_type : str
        Spot type code. Format N_polarPN_equatorialE, examples: 0P1E (zero polar and one equatorial spots)
            1P0E (1 polar and zero equatorial spots), 2P3E (two polar and three equatorial spots).
    rng : np.random.default_rng
        RNG
    
    Returns
    -------
    spots_dict : dict
             {'radii': [],
            'latitude': [],
            'longitude': [],
            'contrast': []}
    """
    N_polar = int(spot_type[0])
    N_equatorial = int(spot_type[2])

    N_spots = N_polar + N_equatorial

    # radius are in the order; first radii are of the polar spots and the next ones are of the equatorial spots.
    # The limits on the radius is coming from the tables in Ikuta et al. 2023.
    spot_radii = rng.uniform(low=5.0, high=30.0, size=N_spots)

    spot_longitudes = []
    spot_latitudes = []
    spot_contrast = []

    if N_polar:
        spot_lon = rng.uniform(low = 0.0, high = 360.0)
        spot_longitudes.append(spot_lon)

        spot_lat = rng.uniform(low = 70.0, high = 90.0) * rng.choice([-1, 1])
        spot_latitudes.append(spot_lat)

        spot_contrast.append(0.5)
        # for i in range(N_polar - 1):
        #     angular_distance = angular_separation(l)
    
    if N_equatorial:
        spot_lon = rng.uniform(low = 0.0, high = 360.0)
        spot_longitudes.append(spot_lon)

        spot_lat = rng.uniform(low = 0.0, high = 35.0) * rng.choice([-1, 1])
        spot_latitudes.append(spot_lat)
        spot_contrast.append(0.5)
    
    return {'radii': spot_radii,
            'latitude': spot_latitudes,
            'longitude': spot_longitudes,
            'contrast': spot_contrast}

def _sample_spot_parameters(
    spot_type='0P1E', rng=np.random.default_rng(seed=42), plot=False
):
    """
    This function samples the spot latitude, longitude and contrast for N_spots
    without overlap, keeping polar spots first and equatorial spots second.

    Parameters
    ----------
    spot_type : str
        Spot type code. Format N_polarPN_equatorialE, examples: 0P1E (zero polar and one equatorial spots)
            1P0E (1 polar and zero equatorial spots), 1P3E (one polar and three equatorial spots).
    rng : np.random.default_rng
        RNG
    plot : bool, optional
        If True, displays a Mollweide projection map of the generated starspots.
    
    Returns
    -------
    spots_dict : dict
             {'radii': [],
            'latitude': [],
            'longitude': [],
            'contrast': []}
    """
    N_polar = int(spot_type[0])
    N_equatorial = int(spot_type[2])

    N_spots = N_polar + N_equatorial

    # radii are in the order: first radii are of the polar spots and the next ones are of the equatorial spots.
    # The limits on the radius are coming from the tables in Ikuta et al. 2023.
    # Sort equatorial radii descending so larger spots place first without jamming.
    polar_radii = rng.uniform(low=5.0, high=30.0, size=N_polar)
    eq_radii = np.sort(rng.uniform(low=5.0, high=30.0, size=N_equatorial))[::-1]
    spot_radii = np.concatenate([polar_radii, eq_radii])

    spot_longitudes = []
    spot_latitudes = []
    spot_contrast = []

    vecs = np.empty((N_spots, 3), dtype=np.float64)
    radii_rad = np.radians(spot_radii)
    z_polar_min = np.sin(np.radians(70.0))
    z_eq_max = np.sin(np.radians(35.0))

    if N_polar:
        z = rng.choice([-1.0, 1.0]) * rng.uniform(low=z_polar_min, high=1.0)
        phi = rng.uniform(low=0.0, high=2.0 * np.pi)

        xy = np.sqrt(1.0 - z * z)
        vecs[0] = [xy * np.cos(phi), xy * np.sin(phi), z]

        spot_lon = float(np.degrees(phi))
        spot_longitudes.append(spot_lon)

        spot_lat = float(np.degrees(np.arcsin(z)))
        spot_latitudes.append(spot_lat)

        spot_contrast.append(0.5)

    if N_equatorial:
        for i in range(N_polar, N_spots):
            r_i = radii_rad[i]
            cos_thresholds = np.cos(radii_rad[:i] + r_i)

            for _ in range(100):
                z = rng.uniform(low=-z_eq_max, high=z_eq_max, size=64)
                phi = rng.uniform(low=0.0, high=2.0 * np.pi, size=64)

                xy = np.sqrt(1.0 - z * z)
                cand_vecs = np.column_stack((xy * np.cos(phi), xy * np.sin(phi), z))

                if i == 0:
                    idx = 0
                else:
                    dot_products = cand_vecs @ vecs[:i].T
                    valid = np.all(dot_products <= cos_thresholds, axis=1)
                    if not np.any(valid):
                        continue
                    idx = np.argmax(valid)

                vecs[i] = cand_vecs[idx]

                spot_lon = float(np.degrees(phi[idx]))
                spot_longitudes.append(spot_lon)

                spot_lat = float(np.degrees(np.arcsin(z[idx])))
                spot_latitudes.append(spot_lat)

                spot_contrast.append(0.5)
                break
            else:
                raise RuntimeError(
                    f"Could not place equatorial spot {i + 1 - N_polar}/{N_equatorial} without overlap."
                )

    if plot:
        fig = plt.figure(figsize=(10, 5))
        ax = fig.add_subplot(111, projection='mollweide')

        # Draw latitude band reference lines (+/- 70 deg polar, +/- 35 deg equatorial)
        lon_grid = np.linspace(-np.pi, np.pi, 300)
        for band_lat, style in [(70.0, '--'), (-70.0, '--'), (35.0, ':'), (-35.0, ':')]:
            ax.plot(lon_grid, np.full_like(lon_grid, np.radians(band_lat)),
                    color='gray', linestyle=style, linewidth=0.9, alpha=0.7)

        # Trace exact spherical cap perimeter for each spot using 3D orthonormal basis
        theta = np.linspace(0.0, 2.0 * np.pi, 120)
        for i in range(N_spots):
            u = vecs[i]
            r = radii_rad[i]
            color = 'crimson' if i < N_polar else 'royalblue'
            label = 'Polar' if (i == 0 and N_polar) else ('Equatorial' if i == N_polar else None)

            # Construct two unit vectors tangent to the sphere at u
            ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            e1 = np.cross(u, ref)
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(u, e1)

            # Points at angular distance r from u
            cap_vecs = (
                np.cos(r) * u
                + np.sin(r) * (np.cos(theta)[:, None] * e1 + np.sin(theta)[:, None] * e2)
            )
            cap_lat = np.arcsin(np.clip(cap_vecs[:, 2], -1.0, 1.0))
            # Wrap longitude into [-pi, pi] for Matplotlib's Mollweide projection
            cap_lon = (np.arctan2(cap_vecs[:, 1], cap_vecs[:, 0]) + np.pi) % (2.0 * np.pi) - np.pi

            # Break line segments where a spot crosses the +/- 180 deg dateline wrap
            jumps = np.where(np.abs(np.diff(cap_lon)) > np.pi)[0] + 1
            for lon_seg, lat_seg in zip(np.split(cap_lon, jumps), np.split(cap_lat, jumps)):
                ax.plot(lon_seg, lat_seg, color=color, linewidth=1.8, label=label)
                label = None  # Avoid duplicate legend entries if split across dateline

            # Mark spot center
            center_lon = (np.radians(spot_longitudes[i]) + np.pi) % (2.0 * np.pi) - np.pi
            center_lat = np.radians(spot_latitudes[i])
            ax.scatter(center_lon, center_lat, color=color, s=20, zorder=5)

        ax.set_title(f'Starspot Map ({spot_type})', pad=15)
        ax.grid(True, alpha=0.4)
        if N_spots > 0:
            ax.legend(loc='upper right')
        plt.tight_layout()
        plt.show()

    return {'radii': spot_radii,
            'latitude': spot_latitudes,
            'longitude': spot_longitudes,
            'contrast': spot_contrast}
        
def make_active_star_population(N_stars = 200, u1=0.5079, u2=0.2239, prot_min = 0.02, prot_max = 30, spot_type = '0P1E', time = np.linspace(0, 10, 1000),
                            flare_rate = 0.04, rng = np.random.default_rng(seed = 42), save_path=''):
    """
    This function will make a population of STARs with random inclination, obliquity and P_rot.

    Parameters
    ----------
    N_stars : int, optional
        Number of stars in the population. Default 200.
    u1 : float, optional
        U1 coeff LD. Default values are coming from Table 1 in Ilin et al. 2023.
    u2 : float, optional
        U2 coeff LD. Default values are coming from Table 1 in Ilin et al. 2023.
    prot_min : float
        Minimum rotation period in the sample.
    prot_max : float
        Maximum rotation period in the sample.
    spot_type : str
        Spot type code. Format N_polarPN_equatorialE, examples: 0P1E (zero polar and one equatorial spots)
            1P0E (1 polar and zero equatorial spots), 2P3E (two polar and three equatorial spots).
    time : np.array
        Time array to evaluate the lightcurve over.
    flare_rate : float
        Flare rate (per day) for the stellar population. (per day)
    rng : np.random.rng
        Random number generator.
    save_path : str
        Path to save the dictionary.
    
    Returns
    -------
    active_star_sample : dict
                {"star":[], ACTIVE_STAR
                "lightcurve":[], lightcurve arrays
                "spot_lc":[], spot only lightcurve
                "flare_lc":[]} flare only lightcurve
    """
    active_stars={"star":[],
                "lightcurve":[],
                "spot_lc":[],
                "flare_lc":[],
                'spot_type':spot_type}

    for i in range(N_stars):
        p_rot = rng.uniform(low = prot_min, high = prot_max)

        cos_i = rng.uniform(low = -1.0, high = 1.0)
        inc = np.rad2deg(np.arccos(cos_i))
        obl = rng.uniform(low=0.0, high=180.0)

        star_name = f"{i:04d}"

        star = STAR(name=star_name, rotational_period=p_rot,
                    inclination=inc, obliquity=obl, u1=u1, u2=u2)

        spots_dict = _sample_spot_parameters(spot_type=spot_type, rng=rng)

        spots = SPOTS(contrasts=spots_dict['contrast'],
                        radii = spots_dict['radii'],
                        longitudes = spots_dict['longitude'],
                        latitudes = spots_dict['latitude'])

        flares = FLARES(flare_rate=flare_rate, time=time, rng=rng) 

        active_star = ACTIVE_STAR(star, spots, flares)

        lightcurve, spots_lc, flares_lc, _ = active_star.compute_lightcurve(time=time, return_components=True, rng=rng)

        active_star.detect_flares()

        active_stars['star'].append(active_star)
        active_stars['lightcurve'].append(lightcurve)
        active_stars['spot_lc'].append(spots_lc)
        active_stars['flare_lc'].append(flares_lc)

        if save_path:
            df = pd.DataFrame(active_stars)
            df.to_pickle(save_path)
    
    return active_stars