import numpy as np
from astropy.coordinates import UnitSphericalRepresentation
from astropy.coordinates.matrix_utilities import rotation_matrix
from astropy.units import deg
from matplotlib.animation import FuncAnimation
from scipy.stats import poisson
import pandas as pd

def FINDflare(flux, error, N1=3, N2=1, N3=3, find_transit=False,
            avg_std=False, std_window=7,
            returnbinary=False, debug=False):
    '''
    The algorithm for local changes due to flares defined by
    S. W. Chang et al. (2015), Eqn. 3a-d
    http://arxiv.org/abs/1510.01005

    Note: this algorithm originally ran over sections without "changes" as
    defined by Change Point Analysis. May have serious problems for data
    with dramatic starspot activity. If possible, remove starspot first!

    Parameters
    ----------
    flux : numpy array
        data to search over
    error : numpy array
        errors corresponding to data.
    N1 : int, optional
        Coefficient from original paper (Default is 3)
        How many times above the stddev is required.
    N2 : int, optional
        Coefficient from original paper (Default is 1)
        How many times above the stddev and uncertainty is required
    N3 : int, optional
        Coefficient from original paper (Default is 3)
        The number of consecutive points required to flag as a flare
    find_transit : bool, optional
        If True the algorithm will find transit instead of flares.
    avg_std : bool, optional
        Should the "sigma" in this data be computed by the median of
        the rolling().std()? (Default is False)
        (Not part of original algorithm)
    std_window : float, optional
        If avg_std=True, how big of a window should it use?
        (Default is 25 data points)
        (Not part of original algorithm)
    returnbinary : bool, optional
        Should code return the start and stop indicies of flares (default,
        set to False) or a binary array where 1=flares (set to True)
        (Not part of original algorithm)
    '''

    med_i = np.nanmedian(flux)

    if debug is True:
        print("DEBUG: med_i = " + str(med_i))
    
    #.... I took this out to input my own standard deviations
    if avg_std is False:        
        sig_i = np.nanstd(flux) # just the stddev of the window #this was the original 

    else:
        # take the average of the rolling stddev in the window.
        # better for windows w/ significant starspots being removed
        sig_i = np.nanmedian(pd.Series(flux).rolling(std_window, center=True).std())
    if debug is True:
        print("DEBUG: sig_i = " + str(sig_i))

    ca = flux - med_i
    cb = np.abs(flux - med_i) / sig_i
    cc = np.abs(flux - med_i - error) / sig_i

    if debug is True:
        print("DEBUG: ")
        print(sum(ca>0))
        print(sum(cb>N1))
        print(sum(cc>N2))

    # pass cuts from Eqns 3a,b,c
    if find_transit:
        ctmp = np.where((ca < 0) & (cb > N1) & (cc > N2))
    else:
        ctmp = np.where((ca > 0) & (cb > N1) & (cc > N2))

    cindx = np.zeros_like(flux)
    cindx[ctmp] = 1

    # Need to find cumulative number of points that pass "ctmp"
    # Count in reverse!
    ConM = np.zeros_like(flux)
    # this requires a full pass thru the data -> bottleneck
    for k in range(2, len(flux)):
        ConM[-k] = cindx[-k] * (ConM[-(k-1)] + cindx[-k])

    # these only defined between dl[i] and dr[i]
    # find flare start where values in ConM switch from 0 to >=N3
    istart_i = np.where((ConM[1:] >= N3) &
                        (ConM[0:-1] - ConM[1:] < 0))[0] + 1

    # use the value of ConM to determine how many points away stop is
    istop_i = istart_i + (ConM[istart_i] - 1)

    istart_i = np.array(istart_i, dtype=np.int64)
    istop_i = np.array(istop_i, dtype=np.int64)

    if returnbinary is False:
        return np.array([istart_i, istop_i])
    else:
        bin_out = np.zeros_like(flux, dtype=np.int64)
        for k in range(len(istart_i)):
            bin_out[istart_i[k]:istop_i[k]+1] = 1
        return bin_out

def _spot_amplitude(flux_t_peak, flux_max, flux_min):
    """
    Calculates the spot amplitude.

    Calculates the spot amplitude of a flare using the formula mentioned in 
    Zhang et al. 2025. It's a value between -1 and 1, where 1 represents point
    near the peak of lightcurve and -1 represents point near the trough of the
    lightcurve.

    Parameters
    ----------
    flux_t_peak : float
        Flux of the rotation model at flare peak time.
    flux_max : float
        Maximum value of flux in the local window.
    flux_min : float
        Minimum value of flux in the local window.

    Returns
    -------
    spot_amplitude : float
        Spot amplitude of the flare.
    """
    return (2*(flux_t_peak - flux_min)/(flux_max - flux_min) - 1)[0]

class STAR:
    """
    Star object.

    Attributes
    ----------
    self.name : str
        Name of the star.
    self.rotational_period : float
        Rotational period of the star in days.
    self.inclination : float
        Inclination of the star in degrees.
    self.obliquity : float
        Obliquity of the star in degrees.
    self.u1 : float
        Quadratic LD law coeff u1.
    self.u2: float
        Quadratic LD law coeff u2.
    self.R_star : numpy.matrix
        Rotational matrix for transforming star's coordinates to observers coordinates.
    self.photosphere_norm : float
        Normalization factor for the limb darkened star.
    self.flare_rate : float
        Number of flares per day for the star.
    
    Methods
    -------
    LD(mu) : func
        Quadratic LD law, here mu is the viewing angle of the point from the center of the disk.
    _calculate_photosphere_norm : func
        Computes the photospheric normalization for the limb darkened star.
    _compute_R_total : func
        Computes the total rotational matrix incorporating spin and
        star_frame --> obs_frame transformation.
    """

    def __init__(self, name, rotational_period = None, inclination = None, obliquity = 0, u1 = None, u2 = None):
        """
        Initializes the star class.

        Parameters
        ----------
        self.name : str
            Name of the star.
        self.rotational_period : float
            Rotational period of the star in days.
        self.inclination : float
            Inclination of the star in degrees.
        self.obliquity : float
            Obliquity of the star in degrees.
        self.u1 : float
            Quadratic LD law coeff u1.
        self.u2: float
            Quadratic LD law coeff u2.
        """
        # Trying to keep everything type safe
        self.name = name
        self.p_rot = np.float64(rotational_period)
        self.inc = np.float64(inclination)
        self.obl = np.float64(obliquity)
        self.u1 = np.float64(u1)
        self.u2 = np.float64(u2)

        if self.inc is not None and self.obl is not None:
            R_inc = rotation_matrix(-(90.0 - self.inc) * deg, axis='y')
            R_obl = rotation_matrix(self.obl * deg, axis='x')
            self.R_star = R_obl @ R_inc
        
        self._calculate_photosphere_norm()
    
    def LD(self, mu):
        """
        Calculates the quadratic LD law.
        
        Parameters
        ----------
        mu : np.array
            Viewing angle of the region wrt to the center of the disk.
        
        Returns
        -------
        LD_intensity : np.array
            LD intensities of the regions.
        """
        u1 = self.u1
        u2 = self.u2
        return 1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) * (1.0 - mu)
    
    def _calculate_photosphere_norm(self):
        """
        Calculates the photosphere normalization with no spots.

        Attributes
        ----------
        self.photosphere_norm : float
            Normalization factor for the limb darkened star.
        """
        u1 = self.u1
        u2 = self.u2

        self.photosphere_norm = np.pi * (1.0 - u1 / 3.0 - u2 / 6.0)

    def _compute_R_total(self, time):
        """
        Computes the total rotation matrix.

        Parameters
        ----------
        time : np.array, days
            Time array over which lightcurve needs to be evaluated.
        
        Returns
        -------
        R_total : np.array(np.matrix)
            Array of rotational matrices which rotates the star and
            transforms from star_frame --> obs_frame.
        """
        phi = (360 * deg) * (time / self.p_rot) + 180 * deg
        R_spin = rotation_matrix(-phi, axis = 'z')
        
        R_total = self.R_star @ R_spin
        return R_total
    
class SPOTS:
    """
    Spot object.
    
    Attributes
    ----------
    self.contrasts : np.array
        Contrasts of the spots. (1-c_starry)
    self.radii : np.array
        Radii of the spots.
    self.lats : np.array
        Latitudes of the spots.
    self.lons : np.array
        Longitudes of the spots.
    
    Methods
    -------
    _make_a_patch : func
        Constructs a segmented circular patch at the pole of the star.
    _get_spot_patch : func 
        Constructs a spotted patch at the specified latitude and longitude.
    add_spots : func
        Adds the starspots on the stellar disk, in the frame of reference of the star.
    """
    def __init__(self, contrasts = np.array([], dtype=np.float32), radii = np.array([], dtype=np.float32),
                longitudes = np.array([], dtype=np.float32), latitudes = np.array([], dtype=np.float32)):
        """
        Initializes the SPOT object.

        Parameters
        ----------
        self.contrasts : np.array
            Contrasts of the spots. (1-c_starry)
        self.radii : np.array
            Radii of the spots.
        self.lats : np.array
            Latitudes of the spots.
        self.lons : np.array
            Longitudes of the spots.
        """
        # Trying to keep everything type safe
        self.contrasts = np.asarray(contrasts, dtype = np.float32)
        self.radii = np.asarray(radii, dtype = np.float32) 
        self.lats = np.asarray(latitudes, dtype = np.float32)
        self.lons = np.asarray(longitudes, dtype = np.float32)
        self.add_spots()
    
    @staticmethod
    def _make_a_patch(patch_radius_deg, N_rings = 5, N_phi = 10):
        """
        This will make the circular patch at the pole of the star.
        
        Parameters
        ----------
        patch_radius : float
            Radius of the patch, in degrees.
        N_rings : int, optional
            Number of rings in the patch, larger values will result in smaller rings
            and will better area estimates.
        N_phi : int, optional
            Number of azimuthal slices in the patch, larger values will result in smaller
            azimuthal slices and will result in better are estimates.
        
        Returns
        -------
        patch_segment_configuration : dict
            This dictionary stores the individual elements which make up a patch.
            {'lats': np.array([]),
            'lons': np.array([]),
            'area': np.array([])}
        """
        patch_radius_rad = np.deg2rad(patch_radius_deg)

        ring_edges = np.linspace(0, patch_radius_rad, N_rings + 1)
        ring_centers = 0.5 * (ring_edges[:-1] + ring_edges[1:])

        phi_edges = np.linspace(0, 2 * np.pi, N_phi + 1)
        phi_centers = 0.5 * (phi_edges[:-1] + phi_edges[1:])
        d_phi = phi_edges[1] - phi_edges[0]

        pi_over_two = np.pi*0.5

        # Now we have the wedges that makes up the patch,
        # each wedge will have some different area on the patch
        # We will now calculate the area of these wedges

        wedge_lats, wedge_lons, wedge_area = [], [], []

        for i, ring_center in enumerate(ring_centers):
            dA = d_phi * (np.cos(ring_edges[i]) - np.cos(ring_edges[i+1]))
            ring_lat = pi_over_two - ring_center

            for phi_center in phi_centers:
                wedge_lats.append(ring_lat)
                wedge_lons.append(phi_center)
                wedge_area.append(dA)
        
        return {'lat': np.array(np.rad2deg(wedge_lats), dtype = np.float64),
                'lon': np.array(np.rad2deg(wedge_lons), dtype = np.float64),
                'area': np.array(wedge_area, dtype = np.float64)}

    def _get_spot_patch(self, patch_radius, patch_latitude, patch_longitude):
        """
        This module will generate a segmented circular patch of a given size at the parsed
        latitude and longitude.

        Parameters
        ----------
        patch_radius : float
            Radius of the circular spot patch.
        patch_latitude : float
            Latitude of the circular spot patch.
        patch_longitude : float
            Longitude of the circular spot patch.

        Returns
        -------
        patch_segments : dict
            {'lat': np.array, 'lon': np.array, 'area': np.array}
        """
        patch_segments = {}

        N_rings = 2*(patch_radius/5)+5
        patch_segment_configuration_at_pole = SPOTS._make_a_patch(patch_radius_deg = patch_radius, N_rings=5, N_phi=10)

        patch_segment_configuration_at_pole['lat'] *= deg 
        patch_segment_configuration_at_pole['lon'] *= deg 

        R_lat = rotation_matrix((90.0 - patch_latitude) * deg, axis='y')
        R_lon = rotation_matrix(-patch_longitude * deg, axis='z')

        patch_segment_configuration = UnitSphericalRepresentation(lat = patch_segment_configuration_at_pole['lat'],
                                                                  lon = patch_segment_configuration_at_pole['lon']).transform(R_lon @ R_lat)

        patch_segments['lat'] = patch_segment_configuration.lat.to_value(deg)
        patch_segments['lon'] = patch_segment_configuration.lon.to_value(deg)
        patch_segments['area'] = patch_segment_configuration_at_pole['area']

        return patch_segments

    def add_spots(self):
        """
        This will add all circular spots on the stellar surface.

        Attributes
        ----------
        self.spot_segments : dict
            Dictionary of all the spot segments on the star.
            {'contrast': [],
            'latitude': [],
            'longitude': [],
            'area': []}
        """
        N_spots = len(self.contrasts)

        spot_patches = {'contrast': [],
                        'latitude': [],
                        'longitude': [],
                        'area': []}

        for i in range(N_spots):
            contrast = self.contrasts[i]
            latitude = self.lats[i]
            longitude = self.lons[i]
            radius = self.radii[i]
            patch_segment = self._get_spot_patch(patch_radius = radius,
                                                patch_latitude = latitude,
                                                patch_longitude = longitude)
            
            N_segment = len(patch_segment['lat'])
            spot_patches['contrast'].extend([contrast] * N_segment)
            spot_patches['latitude'].extend(patch_segment['lat'])
            spot_patches['longitude'].extend(patch_segment['lon'])
            spot_patches['area'].extend(patch_segment['area'])
        
        spot_patches['contrast'] = np.asarray(spot_patches['contrast'])
        spot_patches['latitude'] = np.asarray(spot_patches['latitude'])
        spot_patches['longitude'] = np.asarray(spot_patches['longitude'])
        spot_patches['area'] = np.asarray(spot_patches['area'])

        self.spot_segments = spot_patches

class FLARES:
    """
    Flares object. 

    Attributes
    ----------
    """
    def __init__(self, flare_rate = None, time = np.linspace(0, 1, 100), rng = np.random.default_rng(seed=42)):
        """
        This initializes the flares.

        Parameters
        ----------
        flare_rate : float
            Flare rate of the star (# of flares / day).
        rng : np.random.default_rng
            numpy rng.
        """
        # converting the flare rate from flares per day to flares per T_baseline.
        t_baseline = time[-1] - time[0]
        flare_rate *= t_baseline

        self.flare_rate = flare_rate
        self.time = time
        self.flares = {"t_peak": [],
                                "amplitude": [],
                                "fwhm": []}
        self._get_flares(flare_rate=flare_rate, rng=rng)
        self._compute_flare_lightcurve()
    
    def _compute_flare_lightcurve(self):
        """
        This function will evaluate the flare lightcurve.

        Attributes
        ----------
        self.flare_lc : np.array
            Flare lightcurve evaluated at the time array.
        """
        flare_lc = np.zeros_like(self.time)
        for i in range(len(self.flares['t_peak'])):
            flare_lc += FLARES.aflare1(self.time,
                                        tpeak = self.flares['t_peak'][i],
                                        fwhm = self.flares['fwhm'][i],
                                        ampl = self.flares['amplitude'][i])
        self.flare_lc = flare_lc 

    @staticmethod       
    def aflare1(t, tpeak, fwhm, ampl):
        '''
        The Analytic Flare Model evaluated for a single-peak (classical).
        Reference Davenport et al. (2014) http://arxiv.org/abs/1411.3723

        Use this function for fitting classical flares with most curve_fit
        tools.

        Note: this model assumes the flux before the flare is zero centered

        Parameters
        ----------
        t : 1-d array
            The time array to evaluate the flare over
        tpeak : float
            The time of the flare peak
        fwhm : float
            The "Full Width at Half Maximum", timescale of the flare
        ampl : float
            The amplitude of the flare

        Returns
        -------
        flare : 1-d array
            The flux of the flare model evaluated at each time
        '''
        _fr = [1.00000, 1.94053, -0.175084, -2.24588, -1.12498]
        _fd = [0.689008, -1.60053, 0.302963, -0.278318]

        flare = np.piecewise(t, [(t<= tpeak) * (t-tpeak)/fwhm > -1.,
                                    (t > tpeak)],
                                [lambda x: (_fr[0]+                       # 0th order
                                            _fr[1]*((x-tpeak)/fwhm)+      # 1st order
                                            _fr[2]*((x-tpeak)/fwhm)**2.+  # 2nd order
                                            _fr[3]*((x-tpeak)/fwhm)**3.+  # 3rd order
                                            _fr[4]*((x-tpeak)/fwhm)**4. ),# 4th order
                                lambda x: (_fd[0]*np.exp( ((x-tpeak)/fwhm)*_fd[1] ) +
                                            _fd[2]*np.exp( ((x-tpeak)/fwhm)*_fd[3] ))]
                                ) * np.abs(ampl) # amplitude

        return flare
 
    def _get_flares(self, flare_rate=10, rng = np.random.default_rng(seed=42)):
        """
        Takes in a flare rate (numbers/T_baseline) and samples number of flares with flare parameters for the lightcurve.
        THIS IMPLEMENTATION IS INCORRECT, FOR PROPER POISSON PROCESS TREATMENT YOU NEED TO SAMPLE TIME BETWEEN THE FLARES
        FROM A POISSON DISTRIBUTION

        Parameters
        ----------
        flare_rate : int
            Flare rate in number of flares per day. (Still need to decide what this should be)
        rng : np.random.default_rng
            numpy rng.

        Attributes
        -------
        self.flares : dict
            {'t_peak': [ ],
            'amplitude': [ ], 
            'fwhm': [ ]}
        """
        N_flares = poisson.rvs(mu=flare_rate, random_state = rng)

        log10_fwhm = rng.uniform(low=1.0, high=3.5, size=N_flares) # in seconds
        log10_ampl = rng.uniform(low=-2.0, high=0.0, size=N_flares) # in relative amplitude
        t_peak = rng.choice(self.time, size=N_flares) + (2*rng.random(size=N_flares)-1) * (self.time[1]-self.time[0])

        self.flares['t_peak'] = t_peak
        self.flares['amplitude'] = 10**(log10_ampl)
        self.flares['fwhm'] = 10**(log10_fwhm) / (86400.0)

class SPOTTED_STAR:
    """
    Spotted star object.

    Attributes
    ----------
    self.star : STAR
        STAR object.
    self.spots : SPOTS
        SPOTS object
    
    Methods
    -------
    compute_lightcurve : func
        Computes the lightcurve of the spotted star object.
    animate : func
        Generates the animation for the spotted star which is rotating.
    """
    def __init__(self, star: STAR, spots: SPOTS):
        """
        Initializes the objects.
        """
        self.star = star
        self.spots = spots

    def compute_lightcurve(self, time=np.linspace(0, 1, 50)):
        """
        Computes the lightcurve for the rotating spotted star.

        Parameters
        ----------
        time : np.array, days
            Time array over which lightcurve needs to be evaluated on.
        
        Returns
        -------
        flux : np.array
            Flux array of the spotted star.
        time : np.array
            Time array of over which flux values are evaluated on.
        """
        spot_patch = UnitSphericalRepresentation(lat = self.spots.spot_segments['latitude'] * deg,
                                                  lon = self.spots.spot_segments['longitude'] * deg)
        
        R_total = self.star._compute_R_total(time=time)

        observed_spot_patch = spot_patch[None, :].transform(R_total[:, None, :, :]).to_cartesian()

        mu_spot = observed_spot_patch.x.value

        mu_spot_visible = np.clip(mu_spot, 0.0, None)

        I_photosphere = self.star.LD(mu_spot_visible)

        weights = (1.0 - self.spots.spot_segments['contrast']) * self.spots.spot_segments['area']

        net_deficit = (I_photosphere * mu_spot_visible) @ weights

        dF_spot = -net_deficit / self.star.photosphere_norm

        flux = 1.0 + dF_spot
        return flux, time

    def animate(self, time=None, interval=40, save_path=None):
        """
        Lightweight orthographic sky-plane animation of the rotating spotted star.

        Parameters
        ----------
        time : np.array
            Time over which animation needs to be generated.
        interval : float
            Time interval between two frames.
        save_path : str
            Path to store the generated animation.
        """
        if time is None:
            time = np.linspace(0, self.star.p_rot, 100)

        # Precompute spot positions across all frames in one shot
        spot_patch = UnitSphericalRepresentation(
            lat=self.spots.spot_segments['latitude'] * deg,
            lon=self.spots.spot_segments['longitude'] * deg,
        )
        R_total = self._compute_R_total(time=time)
        obs = spot_patch[None, :].transform(R_total[:, None, :, :]).to_cartesian()

        x = obs.x.value
        y = obs.y.value
        z = obs.z.value
        contrasts = self.spots.spot_segments['contrast']

        # Static limb-darkened background disk
        grid = np.linspace(-1.0, 1.0, 120)
        gy, gz = np.meshgrid(grid, grid)
        r2 = gy**2 + gz**2
        disk = np.full_like(r2, np.nan)
        disk[r2 <= 1.0] = self.star.LD(np.sqrt(1.0 - r2[r2 <= 1.0]))

        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.imshow(disk, origin='lower', extent=[-1, 1, -1, 1], cmap='YlOrBr_r', vmin=0, vmax=1.05)
        ax.add_patch(plt.Circle((0, 0), 1.0, edgecolor='k', facecolor='none', lw=1.2))
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        ax.set_aspect('equal')
        ax.axis('off')

        scat = ax.scatter([], [], c=[], cmap='gray', vmin=0.0, vmax=1.0, s=18, edgecolors='none')
        title = ax.set_title(f"t = {time[0]:.2f}")

        def update(frame):
            vis = x[frame] > 0.0
            scat.set_offsets(np.column_stack((y[frame, vis], z[frame, vis])))
            scat.set_array(contrasts[vis])
            title.set_text(f"{self.star.name} | t = {time[frame]:.2f}")
            return scat, title

        anim = FuncAnimation(fig, update, frames=len(time), interval=interval, blit=True)

        if save_path:
            anim.save(save_path, fps=int(1000 / interval))
        return anim

class ACTIVE_STAR:
    """
    Active star object.

    Attributes
    ----------
    star : STAR
        STAR object.
    spots : SPOTS
        SPOTS object.
    flares : FLARES
        FLARES object
    lightcurves : dict
        {'lightcurve': [], total lightcurve
        'spot_lc': [], spot only lightcurve
        'flare_lc': []} flare only lightcurve
    detected_flares : dict
        {'i_start': [],
        'i_stop': [],
        't_start': [], (days)
        't_peak': [], (days)
        't_stop': [], (days)
        'duration': [], (seconds)
        'amplitude': [], (normalized flux)
        'spot_amplitude': [],
        'flux_t_peak': []}
    """
    def __init__(self, star: STAR, spots: SPOTS, flares: FLARES):
        """
        This initializes the Active star object.

        Parameters
        ----------
        star : STAR
            STAR object.
        spots : SPOTS
            SPOTS object.
        flares : FLARES
            FLARES object
        """
        self.star = star
        self.spots = spots
        self.flares = flares
        self.detected_flares = {'i_start': [],
            'i_stop': [],
            't_start': [],
            't_peak': [],
            't_stop': [],
            'duration': [],
            'amplitude': [],
            'spot_amplitude': [],
            'flux_t_peak': []}

        # Making a flare template
        flare_patch_template = SPOTS._make_a_patch(
            patch_radius_deg=0.9, N_rings=3, N_phi=5 # Value for the flare patch is coming from Table 1 Ilin et al. 2023
        )

        lat_fl_template_rad = np.deg2rad(flare_patch_template['lat'])
        lon_fl_template_rad = np.deg2rad(flare_patch_template['lon'])
        cos_lat = np.cos(lat_fl_template_rad)

        xyz_template = np.column_stack([
            cos_lat * np.cos(lon_fl_template_rad),
            cos_lat * np.sin(lon_fl_template_rad),
            np.sin(lat_fl_template_rad),
        ])

        weights_template = flare_patch_template['area'] / np.sum(flare_patch_template['area'])

        self.flare_template_xyz = xyz_template
        self.flare_template_weights = weights_template

        if self.spots is not None and len(self.spots.spot_segments['area']) > 0:
            lat_spot_rad = np.deg2rad(self.spots.spot_segments['latitude'])
            lon_spot_rad = np.deg2rad(self.spots.spot_segments['longitude'])
            cos_lat_spot = np.cos(lat_spot_rad)

            self.spots_xyz = np.column_stack([
                cos_lat_spot * np.cos(lon_spot_rad),
                cos_lat_spot * np.sin(lon_spot_rad),
                np.sin(lat_spot_rad),
            ])
            self.spots_weight = (
                (1.0 - self.spots.spot_segments['contrast']) * self.spots.spot_segments['area']
            )

    def _add_flares_on_spots(self, rng = np.random.default_rng(seed=42)):
        """
        This function adds the flares on spots. Larger spots will be more likely to be chosen.

        Parameters
        ----------
        rng : np.random.default_rng
            rng seed. If None then reseeds using np.random.seed.
        """

        N_flares = len(self.flares.flares['t_peak'])
        N_segments = len(self.spots.spot_segments['latitude'])

        segment_idx = rng.integers(low = 0, high = N_segments, size=N_flares)

        target_lats = self.spots.spot_segments['latitude'][segment_idx] + rng.random(size=N_flares) * 0.5
        target_lons = self.spots.spot_segments['longitude'][segment_idx] + rng.random(size=N_flares) * 0.5

        # Rotate north pole [0, 0, 1] -> [cos(lat)cos(lon), cos(lat)sin(lon), sin(lat)]
        theta = np.deg2rad(90.0 - target_lats)
        phi = np.deg2rad(target_lons)

        ct, st = np.cos(theta), np.sin(theta)
        cp, sp = np.cos(phi), np.sin(phi)

        R_loc = np.empty((N_flares, 3, 3), dtype=np.float64)
        R_loc[:, 0, 0] = cp * ct
        R_loc[:, 0, 1] = -sp
        R_loc[:, 0, 2] = cp * st
        R_loc[:, 1, 0] = sp * ct
        R_loc[:, 1, 1] = cp
        R_loc[:, 1, 2] = sp * st
        R_loc[:, 2, 0] = -st
        R_loc[:, 2, 1] = 0.0
        R_loc[:, 2, 2] = ct

        self.flares_xyz = np.einsum('nij,kj->nki', R_loc, self.flare_template_xyz)

        self.flare_centers_xyz = np.column_stack([
            np.cos(np.deg2rad(target_lats)) * np.cos(np.deg2rad(target_lons)),
            np.cos(np.deg2rad(target_lats)) * np.sin(np.deg2rad(target_lons)),
            np.sin(np.deg2rad(target_lats)),
        ])

    def compute_lightcurve(self, time, seed_spots=0, return_animation_data = False, return_components = False, rng = np.random.default_rng(seed=42)):
        """
        Computes the light curve over the time array (days), and optionally
        precomputes projected geometry and flux data for animation.

        Parameters
        ----------
        time : np.array
            Time array to evaluate the flux over (days).
        return_animation_data : bool, optional
            If True, also returns a dictionary of precomputed 2D projections and
            per-flare flux time series for `animate()`.
        seed_spots : float, optional
            Seed for the rng to add flares on spot patches.
        return_components : bool, optional
            If True it will return the total_lc, spot_lc and flare_lc.
        rng : np.random.default_rng
            rng seed. If None then reseeds using np.random.seed.

        Returns
        -------
        total_lc : np.array
            Lightcurve of the active star.
        time : np.array
            Time over which lightcurve is evaluated.
        anim_data : dict (only if return_animation_data=True)
            Precomputed coordinates, polygons, and per-flare fluxes.
        """
        self._add_flares_on_spots(rng=rng)

        time = np.asarray(time, dtype=np.float64)
        R_total = self.star._compute_R_total(time=time)
        R_total_x = R_total[:, 0, :]

        # Spot modulation
        has_spots = self.spots is not None and len(self.spots.spot_segments['area']) > 0
        dF_spots = np.zeros_like(time, dtype=np.float64)
        if has_spots:
            spot_visibility = np.clip(R_total_x @ self.spots_xyz.T, 0.0, None)
            dF_spots = -((self.star.LD(spot_visibility) * spot_visibility) @ self.spots_weight) / self.star.photosphere_norm

        # Flare emission with amplitude-dependent cutoff
        cutoff_th = 1e-6
        has_flares = self.flares is not None and len(self.flares.flares['t_peak']) > 0
        dF_flares = np.zeros_like(time, dtype=np.float64)

        if has_flares:
            flare_amplitudes = self.flares.flares['amplitude']
            fwhms = self.flares.flares['fwhm']
            t_peaks = self.flares.flares['t_peak']
            n_flares = len(t_peaks)

            tau_cutoff = np.maximum(35.0, 12.0 * np.log(np.maximum(flare_amplitudes * 0.25 / cutoff_th, 1.0)))
            t_start = t_peaks - 3.0 * fwhms
            t_end = t_peaks + tau_cutoff * fwhms

            i0_all = np.searchsorted(time, t_start, side='left')
            i1_all = np.searchsorted(time, t_end, side='right')

            if return_animation_data:
                flare_flux_ts = np.zeros((len(time), n_flares), dtype=np.float64)

            for i in range(n_flares):
                i0, i1 = i0_all[i], i1_all[i]
                if i0 >= i1:
                    continue

                flare_amp_t = FLARES.aflare1(time[i0:i1], t_peaks[i], fwhms[i], flare_amplitudes[i])
                flare_visibility = np.clip(R_total_x[i0:i1] @ self.flares_xyz[i].T, 0.0, None)
                geometric_projection = (self.star.LD(flare_visibility) * flare_visibility) @ self.flare_template_weights

                flare_flux_i = flare_amp_t * geometric_projection
                dF_flares[i0:i1] += flare_flux_i
                if return_animation_data:
                    flare_flux_ts[i0:i1, i] = flare_flux_i

        total_lc = 1.0 + dF_spots + dF_flares
        spot_lc = 1.0 + dF_spots
        flare_lc = dF_flares

        self.lightcurves = {'lightcurve': total_lc,
                            'spot_lc': spot_lc,
                            'flare_lc': flare_lc}
        
        self.time = time

        if not return_animation_data:
            if return_components:
                return total_lc, spot_lc, flare_lc, time
            else:
                return total_lc, time

        # --- Precompute all 3D -> 2D sky projections for animate() ---
        lon_grid = np.linspace(0, 2 * np.pi, 200)
        eq_xyz = np.column_stack([np.cos(lon_grid), np.sin(lon_grid), np.zeros_like(lon_grid)])
        eq_rot = np.einsum('tij,kj->tki', R_total, eq_xyz)

        anim_data = {
            'eq_rot': eq_rot,
            'has_spots': has_spots,
            'has_flares': has_flares,
        }

        if has_spots:
            spot_rads = np.deg2rad(np.atleast_1d(self.spots.radii))
            spot_contrasts = np.atleast_1d(self.spots.contrasts)
            n_spots = len(spot_rads)
            segs_per_spot = len(self.spots_xyz) // n_spots

            # Derive each spot's center directly from self.spots_xyz so circles match flares & physics 1:1
            n_vec = np.array([
                np.mean(self.spots_xyz[s * segs_per_spot : (s + 1) * segs_per_spot], axis=0)
                for s in range(n_spots)
            ])
            n_vec /= np.linalg.norm(n_vec, axis=1, keepdims=True)

            ref = np.where(
                np.abs(n_vec[:, 2:3]) < 0.9,
                np.array([[0.0, 0.0, 1.0]]),
                np.array([[1.0, 0.0, 0.0]]),
            )
            e1 = np.cross(ref, n_vec)
            e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
            e2 = np.cross(n_vec, e1)

            angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
            cos_a, sin_a = np.cos(angles)[None, :], np.sin(angles)[None, :]
            r_rad = spot_rads[:, None]

            circle_xyz = (
                np.cos(r_rad)[:, :, None] * n_vec[:, None, :]
                + np.sin(r_rad)[:, :, None]
                * (cos_a[:, :, None] * e1[:, None, :] + sin_a[:, :, None] * e2[:, None, :])
            )

            centers_rot = np.einsum('tij,nj->tni', R_total, n_vec)
            circles_rot = np.einsum('tij,nvj->tnvi', R_total, circle_xyz)

            # Project far-side vertices (x < 0) onto the stellar limb (r = 1)
            yz = circles_rot[..., 1:3].copy()
            behind = circles_rot[..., 0] < 0.0
            if np.any(behind):
                yz_behind = yz[behind]
                norms = np.linalg.norm(yz_behind, axis=-1, keepdims=True)
                yz[behind] = yz_behind / np.maximum(norms, 1e-8)

            anim_data['spot_centers_rot'] = centers_rot
            anim_data['spot_circles_2d'] = yz
            anim_data['spot_visible_mask'] = centers_rot[..., 0] > -np.sin(spot_rads)[None, :]
            anim_data['spot_contrasts'] = spot_contrasts

        if has_flares:
            anim_data['flare_centers_rot'] = np.einsum('tij,nj->tni', R_total, self.flare_centers_xyz)
            anim_data['flare_flux_ts'] = flare_flux_ts
            nonzero_peaks = np.max(flare_flux_ts, axis=0)
            nonzero_peaks = nonzero_peaks[nonzero_peaks > 0]
            anim_data['ref_flare_flux'] = (
                max(np.percentile(nonzero_peaks, 90), 1e-5) if len(nonzero_peaks) > 0 else 1e-4
            )

        return total_lc, time, anim_data

    def detect_flares(self):
        """
        This function will detect the flares in the active star.

        Attributes
        ----------
        detected_flares : dict
            {'i_start': [],
            'i_stop': [],
            't_start': [], (days)
            't_peak': [], (days)
            't_stop': [], (days)
            'duration': [], (seconds)
            'amplitude': [], (normalized flux)
            'spot_amplitude': []}
        """
        flare_flux = self.lightcurves['flare_lc']
        flare_flux_err = np.ones(len(self.lightcurves['flare_lc']))
        start, stop = FINDflare(flux=flare_flux, error=flare_flux_err, N1=3, N2=1, N3=3, avg_std=True, std_window=5)

        for i in range(len(start)):
            flare_chunk = flare_flux[start[i]:stop[i]+1]
            flare_peak_index = start[i]+np.argmax(flare_flux[start[i]:stop[i]+1])
            flare_t_peak = self.time[flare_peak_index]

            self.detected_flares['i_start'].append(start[i])
            self.detected_flares['i_stop'].append(stop[i])
            self.detected_flares['t_start'].append(self.time[start[i]])
            self.detected_flares['t_peak'].append(flare_t_peak)
            self.detected_flares['t_stop'].append(self.time[stop[i]])
            self.detected_flares['duration'].append((self.time[stop[i]] - self.time[start[i]]) * 86400)
            self.detected_flares['amplitude'].append(flare_flux[flare_peak_index])

            p_rot = self.star.p_rot
            window = 4*p_rot

            t_peak = flare_t_peak
            arg_t_peak = np.where(self.time == t_peak)[0]

            mask = np.where(np.absolute(self.time-t_peak)<=window/2)[0]

            flux_t_peak = self.lightcurves['lightcurve'][arg_t_peak]
            self.detected_flares['flux_t_peak'].append(flux_t_peak)

            spot_flux = self.lightcurves['spot_lc']
            flux_t_peak = spot_flux[arg_t_peak]
            flux_max = max(spot_flux[mask])
            flux_min = min(spot_flux[mask])

            spot_amp = _spot_amplitude(flux_t_peak, flux_max, flux_min)

            self.detected_flares['spot_amplitude'].append(spot_amp)

    def animate(self, time, step=None, interval=40, save_path=None):
        """
        Pure plotting function that renders the precomputed output from
        `compute_lightcurve(time, return_animation_data=True)`.
        """
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
        from matplotlib.collections import PolyCollection

        mpl.rcParams['animation.embed_limit'] = 100

        lc, time, data = self.compute_lightcurve(time, return_animation_data=True)

        if step is None:
            step = max(1, len(time) // 200)
        frame_indices = np.arange(0, len(time), step)
        n_frames = len(frame_indices)

        fig, (ax_star, ax_lc) = plt.subplots(
            1, 2, figsize=(12, 5.2), gridspec_kw={'width_ratios': [1, 1.4]}
        )
        fig.patch.set_facecolor('#0b0d17')

        ax_star.set_facecolor('#0b0d17')
        ax_star.set_xlim(-1.25, 1.25)
        ax_star.set_ylim(-1.25, 1.25)
        ax_star.set_aspect('equal')
        ax_star.axis('off')

        for r_ring, col, alp in [
            (1.03, '#ff9e2c', 0.15),
            (1.0, '#d97218', 1.0),
            (0.95, '#ef8a22', 1.0),
            (0.85, '#ffaa33', 1.0),
        ]:
            ax_star.add_patch(plt.Circle((0, 0), r_ring, color=col, alpha=alp, zorder=1))

        eq_line, = ax_star.plot([], [], color='#9e4700', lw=0.8, alpha=0.35, zorder=2)
        spot_polys = PolyCollection([], edgecolors='none', zorder=3)
        ax_star.add_collection(spot_polys)

        flare_outer = ax_star.scatter([], [], zorder=4, edgecolors='none')
        flare_mid = ax_star.scatter([], [], zorder=5, edgecolors='none')
        flare_core = ax_star.scatter([], [], zorder=6, edgecolors='none')

        time_text = ax_star.text(
            0.0, -1.16, '', color='white', ha='center', fontsize=10, family='monospace'
        )

        # Light curve panel
        ax_lc.set_facecolor('#111424')
        ax_lc.plot(time, lc, color='#4cc9f0', lw=1.2, alpha=0.85)
        lc_cursor, = ax_lc.plot([], [], 'o', color='#ffbe0b', markersize=7, zorder=7)
        lc_vline = ax_lc.axvline(time[0], color='#ffbe0b', ls='--', lw=0.9, alpha=0.5)

        ax_lc.set_xlim(time[0], time[-1])
        lc_span = np.max(lc) - np.min(lc) + 1e-8
        pad = 0.08 * lc_span
        ax_lc.set_ylim(np.min(lc) - pad, np.max(lc) + pad)
        ax_lc.set_xlabel('Time (days)', color='white')
        ax_lc.set_ylabel('Normalized Flux', color='white')
        ax_lc.tick_params(colors='white')
        for spine in ax_lc.spines.values():
            spine.set_color('#333856')

        plt.tight_layout()

        vis_thresh = 0.003 * lc_span

        def update(frame_num):
            idx = frame_indices[frame_num]

            # 1. Equator
            eq_frame = data['eq_rot'][idx]
            vis_eq = eq_frame[:, 0] > 0
            eq_line.set_data(
                np.where(vis_eq, eq_frame[:, 1], np.nan),
                np.where(vis_eq, eq_frame[:, 2], np.nan),
            )

            # 2. Spots (smooth limb-wrapping circles)
            if data['has_spots']:
                vis = data['spot_visible_mask'][idx]
                if np.any(vis):
                    spot_polys.set_verts(data['spot_circles_2d'][idx, vis])
                    x_vis = np.clip(data['spot_centers_rot'][idx, vis, 0], 0.0, 1.0)
                    shade = np.clip(data['spot_contrasts'][vis], 0.05, 0.85)
                    rgba = np.zeros((np.sum(vis), 4))
                    rgba[:, 0] = 0.35 * shade
                    rgba[:, 1] = 0.12 * shade
                    rgba[:, 2] = 0.03 * shade
                    rgba[:, 3] = np.clip(0.65 + 0.30 * x_vis, 0.45, 0.95)
                    spot_polys.set_facecolor(rgba)
                else:
                    spot_polys.set_verts([])

            # 3. Flares (per-flare peak-hold across [i0:i1])
            if data['has_flares']:
                i0 = frame_indices[frame_num]
                i1 = frame_indices[frame_num + 1] if frame_num + 1 < n_frames else len(time)

                bin_flux = data['flare_flux_ts'][i0:i1]
                f_flux = np.max(bin_flux, axis=0)
                best_t_per_flare = i0 + np.argmax(bin_flux, axis=0)

                f_centers = data['flare_centers_rot'][best_t_per_flare, np.arange(len(f_flux))]
                active = (f_centers[:, 0] > 0) & (f_flux > vis_thresh)

                if np.any(active):
                    offsets = f_centers[active, 1:3]
                    # No artificial 0.05 floor: faint tails smoothly shrink to near zero
                    rel_amp = np.clip(f_flux[active] / data['ref_flare_flux'], 0.0, 1.5)
                    intensity = np.clip(rel_amp, 0.0, 1.0)
                    n_act = np.sum(active)

                    # 1. Outer diffuse halo (scales directly with flux)
                    flare_outer.set_offsets(offsets)
                    flare_outer.set_sizes(15.0 + 1600.0 * rel_amp)
                    c_out = np.zeros((n_act, 4))
                    c_out[:, 0], c_out[:, 1], c_out[:, 2] = 1.0, 0.42, 0.05
                    c_out[:, 3] = 0.45 * (intensity ** 0.7)
                    flare_outer.set_facecolor(c_out)

                    # 2. Mid corona (transitions from warm orange in tails to bright gold at peak)
                    flare_mid.set_offsets(offsets)
                    flare_mid.set_sizes(6.0 + 520.0 * rel_amp)
                    c_mid = np.zeros((n_act, 4))
                    c_mid[:, 0] = 1.0
                    c_mid[:, 1] = 0.55 + 0.35 * intensity
                    c_mid[:, 2] = 0.10 + 0.25 * intensity
                    c_mid[:, 3] = 0.80 * (intensity ** 0.8)
                    flare_mid.set_facecolor(c_mid)

                    # 3. Hot white core (only bright and large near peak; faint & tiny during decay)
                    flare_core.set_offsets(offsets)
                    flare_core.set_sizes(2.0 + 110.0 * (rel_amp ** 1.1))
                    c_core = np.ones((n_act, 4))
                    c_core[:, 1] = 0.85 + 0.15 * intensity
                    c_core[:, 2] = 0.40 + 0.55 * intensity
                    c_core[:, 3] = np.clip(intensity ** 0.9, 0.05, 1.0)
                    flare_core.set_facecolor(c_core)
                else:
                    empty = np.empty((0, 2))
                    flare_outer.set_offsets(empty)
                    flare_mid.set_offsets(empty)
                    flare_core.set_offsets(empty)

            # 4. Light curve cursor
            lc_cursor.set_data([time[idx]], [lc[idx]])
            lc_vline.set_xdata([time[idx], time[idx]])
            time_text.set_text(f"t = {time[idx]:.3f} d | Flux = {lc[idx]:.5f}")

            return eq_line, spot_polys, flare_outer, flare_mid, flare_core, lc_cursor, lc_vline, time_text

        anim = FuncAnimation(fig, update, frames=n_frames, interval=interval, blit=False)

        if save_path:
            anim.save(save_path, fps=1000 // interval, dpi=100)

        plt.close(fig)
        return anim