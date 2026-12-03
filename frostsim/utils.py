import numpy as np

from .core import STAR, SPOTS, FLARES, ACTIVE_STAR, FINDflare, _spot_amplitude

def _sample_spot_parameters(spot_type = '0P1E'):
    """
    This function samples the spot latitude, longitude and constrast for N_spots.

    Current implementation works for '0P1E' and '1P0E' cases only.

    Parameters
    ----------
    spot_type : str
        Spot type code. Format N_polarPN_equatorialE, examples: 0P1E (zero polar and one equatorial spots)
            1P0E (1 polar and zero equatorial spots), 2P3E (two polar and three equatorial spots).
    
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
    spot_radii = np.random.uniform(low=5.0, high=30.0, size=N_spots)

    spot_longitude = np.random.uniform(low=0.0, high=360.0)

    spot_longitudes = []
    spot_latitudes = []
    spot_contrast = []

    if N_polar:
        spot_lon = np.random.uniform(low = 0.0, high = 360.0)
        spot_longitudes.append(spot_lon)

        spot_lat = np.random.uniform(low = 70.0, high = 90.0) * np.random.choice([-1, 1])
        spot_latitudes.append(spot_lat)

        spot_contrast.append(0.5)
        # for i in range(N_polar - 1):
        #     angular_distance = angular_separation(l)
    
    if N_equatorial:
        spot_lon = np.random.uniform(low = 0.0, high = 360.0)
        spot_longitudes.append(spot_lon)

        spot_lat = np.random.uniform(low = 0.0, high = 35.0) * np.random.choice([-1, 1])
        spot_latitudes.append(spot_lat)
        spot_contrast.append(0.5)
    
    return {'radii': spot_radii,
            'latitude': spot_latitudes,
            'longitude': spot_longitudes,
            'contrast': spot_contrast}
        
def make_active_star_population(N_stars = 200, u1=0.5079, u2=0.2239, prot_min = 0.02, prot_max = 30, spot_type = '0P1E', time = np.linspace(0, 10, 1000),
                            flare_rate = 0.04, rng = np.random.default_rng(seed = 42)):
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

        spots_dict = _sample_spot_parameters(spot_type=spot_type)

        spots = SPOTS(contrasts=spots_dict['contrast'],
                        radii = spots_dict['radii'],
                        longitudes = spots_dict['longitude'],
                        latitudes = spots_dict['latitude'])

        flares = FLARES(flare_rate=flare_rate, time=time, rng=rng) 

        active_star = ACTIVE_STAR(star, spots, flares)

        lightcurve, spots_lc, flares_lc, time = active_star.compute_lightcurve(time=time, return_components=True, rng=rng)

        active_star.detect_flares()

        active_stars['star'].append(active_star)
        active_stars['lightcurve'].append(lightcurve)
        active_stars['spot_lc'].append(spots_lc)
        active_stars['flare_lc'].append(flares_lc)
    
    return active_stars