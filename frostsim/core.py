import numpy as np
from astropy.coordinates import UnitSphericalRepresentation
from astropy.coordinates.matrix_utilities import rotation_matrix
from astropy.units import deg
from matplotlib.animation import FuncAnimation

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
    
    Methods
    -------
    LD(mu) : func
        Quadratic LD law, here mu is the viewing angle of the point from the center of the disk.
    _calculate_photosphere_norm : func
        Computes the photospheric normalization for the limb darkened star.
    """

    def __init__(self, name, rotational_period = None, inclination = None, obliquity = None, u1 = None, u2 = None):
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
    
    def _make_a_patch(self, patch_radius_deg, N_rings = 5, N_phi = 10):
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

        patch_segment_configuration_at_pole = self._make_a_patch(patch_radius_deg = patch_radius)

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
    """
    def __init__():
        """
        Initilizes the object.
        """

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
    _compute_R_total : func
        Computes the total rotational matrix incorporating spin and
        star_frame --> obs_frame transformation.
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
        phi = (360 * deg) * (time / self.star.p_rot) + 180 * deg
        R_spin = rotation_matrix(-phi, axis = 'z')
        
        R_total = self.star.R_star @ R_spin
        return R_total
    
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
        
        R_total = self._compute_R_total(time=time)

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
    """
    def __init__():
        """
        Initilizes the object.
        """