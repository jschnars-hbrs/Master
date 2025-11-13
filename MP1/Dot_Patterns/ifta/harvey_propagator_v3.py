
import numpy as np
from matplotlib import pyplot as plt
from matplotlib import image
from scipy.interpolate import griddata
from scipy.signal import convolve2d


class Simulator:
    def __init__(self, wavelength=0.94, z=1e6):
        self.wavelength = wavelength
        self.pi = np.pi
        self.k = 2 * self.pi / self.wavelength
        self.um = 1
        self.mm = 1000 * self.um
        self.m = 1000 * self.mm
        self.complex_mask = None
        self.farfield_plane = None
        self.farfield = None
        self.farfield_x = None
        self.farfield_y = None
        self.z = z
    
    def set_grids_from_cghsize(self, target_diameter = (1e6,1e6), mask_size = (150, 150), oversampling = 1):
        #set grids so that the farfield will include the given target 
        z = self.z
        opening_angle_x = np.arctan(target_diameter[0]/2/z) 
        opening_angle_y = np.arctan(target_diameter[1]/2/z) 
        pixel_pitch_x = self.wavelength/(2*np.sin(opening_angle_x)) 
        pixel_pitch_y = self.wavelength/(2*np.sin(opening_angle_y)) 
        mask_size = mask_size*oversampling
        self.n_x = int(mask_size[0]/pixel_pitch_x) 
        self.n_y =  int(mask_size[1]/pixel_pitch_y)
        self.n_x = 2**(int(np.ceil(np.log2(self.n_x))))
        self.n_y = 2**(int(np.ceil(np.log2(self.n_y))))
        self.x = np.linspace(-mask_size[0]/2, mask_size[0]/2, self.n_x)
        self.y = np.linspace(-mask_size[1]/2, mask_size[1]/2, self.n_y)
        self.X, self.Y = np.meshgrid(self.x, self.y)
        alpha = np.arange(-self.X.shape[1]/2, self.X.shape[1]/2, 1)/((self.X[0, 1] - self.X[0, 0]) * self.X.shape[1])
        beta = np.arange(-self.Y.shape[0]/2, self.Y.shape[0]/2, 1)/((self.Y[1, 0] - self.Y[0, 0]) * self.Y.shape[0])

        self.alpha, self.beta = np.meshgrid(alpha, beta)
        self.gamma = np.sqrt(1 - self.alpha ** 2 - self.beta ** 2)
        self.R_strich = z / self.gamma
        self.c = self.gamma * np.exp(1j * self.k * self.R_strich) / (1j * self.wavelength * self.R_strich)
        self.hemisphere_constant = self.gamma*np.exp(1j*self.k*self.z)/(1j*self.wavelength*self.z)
        
        print("Grid size is "+ str((self.n_x, self.n_y))+ " Pixels, ensure this is at least twice as large as your target pixel size")
    
    def set_grids_from_n_pixels(self, target_diameter = (1e6,1e6), n_pixels = (2**8,2**8)):
        #set grids so that the farfield will include the given target 
        z = self.z
        opening_angle_x = np.arctan(target_diameter[0]/2/z) 
        opening_angle_y = np.arctan(target_diameter[1]/2/z) 
        pixel_pitch_x = self.wavelength/(2*np.sin(opening_angle_x)) 
        pixel_pitch_y = self.wavelength/(2*np.sin(opening_angle_y)) 
        self.n_x = int(n_pixels[0])
        self.n_y = int(n_pixels[1])
        #self.n_x = 2**(int(np.ceil(np.log2(self.n_x)))) #ensure number of pixels is a multiple of 2 for efficient computing
        #self.n_y = 2**(int(np.ceil(np.log2(self.n_y))))
        mask_size = (pixel_pitch_x*self.n_x,pixel_pitch_y*self.n_y)
        self.x = np.linspace(-mask_size[0]/2, mask_size[0]/2, self.n_x)
        self.y = np.linspace(-mask_size[1]/2, mask_size[1]/2, self.n_y)
        self.X, self.Y = np.meshgrid(self.x, self.y)
        alpha = np.arange(-self.X.shape[1]/2, self.X.shape[1]/2, 1)/((self.X[0, 1] - self.X[0, 0]) * self.X.shape[1])*self.wavelength
        beta = np.arange(-self.Y.shape[0]/2, self.Y.shape[0]/2, 1)/((self.Y[1, 0] - self.Y[0, 0]) * self.Y.shape[0])*self.wavelength
        self.alpha, self.beta = np.meshgrid(alpha, beta)
        self.gamma = np.sqrt(1 - self.alpha ** 2 - self.beta ** 2)
        self.R_strich = z / self.gamma
        self.c = self.gamma * np.exp(1j * self.k * self.R_strich) / (1j * self.wavelength * self.R_strich)
        self.hemisphere_constant = self.gamma*np.exp(1j*self.k*self.z)/(1j*self.wavelength*self.z)
        
        print("Pixel Size is "+ str((pixel_pitch_x, pixel_pitch_y))+ " um at a resolution of " + str((self.n_x,self.n_y)))
    
    def get_phase(self, h, n):
        """
        Calculates the phase shift given the height and refractive index.

        Parameters
        ----------
        h : float or ndarray
            Height data.
        n : float
            Refractive index of the material.

        Returns
        -------
        float or ndarray
            Calculated phase shift.
        """
        return h/self.wavelength* 2 * np.pi * (n - 1)

    def resample(self, resampled_field_resolution=(2**8, 2**8),
                 resampled_field_size=(1e6, 1e6), interpolation = "nearest"):
        """
        resample internal farfield to regular sampling

        Parameters
        ----------
        resampled_field_resolution : TYPE, optional
            DESCRIPTION. The default is (2**8, 2**8).
        resampled_field_size : TYPE, optional
            DESCRIPTION. The default is (1e6, 1e6).

        Returns
        -------
        resampled_x : TYPE
            DESCRIPTION.
        resampled_y : TYPE
            DESCRIPTION.
        grid_a : TYPE
            DESCRIPTION.

        """
        mask = np.isnan(self.farfield_x) | np.isnan(self.farfield_y) | np.isnan(self.farfield_plane)
        farfield_x = self.farfield_x[~mask]
        farfield_y = self.farfield_y[~mask]
        farfield = self.farfield_plane[~mask]
        resampled_x = np.linspace(
            -resampled_field_size[0]/2, resampled_field_size[0]/2, resampled_field_resolution[0])
        resampled_y = np.linspace(
            -resampled_field_size[1]/2, resampled_field_size[1]/2, resampled_field_resolution[1])
        gridX, gridY = np.meshgrid(resampled_x, resampled_y)
        points = np.asarray(
            (farfield_x.flatten(), farfield_y.flatten())).transpose()
        grid_a = griddata(points, farfield, (gridX, gridY), method=interpolation)
        return resampled_x, resampled_y, grid_a

    def square_sag_profile(self, radius_x, radius_y, K_x, K_y, x_off=0, y_off=0):
        """
        
        Parameters
        ----------
        radius_x : TYPE
            DESCRIPTION.
        radius_y : TYPE
            DESCRIPTION.
        K_x : TYPE
            DESCRIPTION.
        K_y : TYPE
            DESCRIPTION.
        x_off : TYPE, optional
            DESCRIPTION. The default is 0.
        y_off : TYPE, optional
            DESCRIPTION. The default is 0.

        Returns
        -------
        sag profile

        """
        term_x = (K_x + 1) * ((self.X - x_off) / radius_x) ** 2
        term_y = (K_y + 1) * ((self.Y - y_off) / radius_y) ** 2
        sag_x = -1 * (self.X- x_off) ** 2 / (radius_x *
                                         (1 + np.sqrt(np.abs(1 - term_x))))
        sag_y = -1 * (self.Y - y_off) ** 2 / (radius_y *
                                         (1 + np.sqrt(np.abs(1 - term_y))))
        return sag_x + sag_y

    def sag_profile(self, x, y, Radius, K, r_off):
        """
        Calculates the sag profile for a circular aperture.

        Parameters
        ----------
        x : ndarray
            x-coordinates of the grid.
        y : ndarray
            y-coordinates of the grid.
        Radius : float
            Radius of curvature.
        K : float
            Conic constant.
        r_off : float
            Radial offset.

        Returns
        -------
        ndarray
            Sag profile of the circular aperture.
        """
        r = np.sqrt(x ** 2 + y ** 2)
        term = (K + 1) * ((r - r_off) / Radius) ** 2
        return -1 * (r - r_off) ** 2 / (Radius * (1 + np.sqrt(1 - term)))

    def import_cgh(self, path, height, pixel_pitch_x, pixel_pitch_y, n=1.502, tile=(1, 1)):
        """
        Imports a computer-generated hologram (CGH) from a given path.

        Parameters
        ----------
        path : str
            Path to the image file containing the CGH height map.
        height : float
            Height scaling factor.
        pixel_pitch_x : float
            Pixel pitch in the x-direction.
        pixel_pitch_y : float
            Pixel pitch in the y-direction.
        n : float, optional
            Refractive index of the CGH medium. Default is 1.502.
        tile : tuple of int, optional
            Amount of tiling along the x and y axes. Default is (1,1).

        Returns
        -------
        """
        h_image = image.imread(path)
        h_image = np.flip(h_image, 0)
        cgh_height = h_image * height 
        cgh_height = np.tile(cgh_height, tile)
        n_x = cgh_height.shape[1]
        n_y = cgh_height.shape[0]
        x = np.linspace(-n_x * pixel_pitch_x / 2,
                        n_x * pixel_pitch_x / 2, n_x)
        y = np.linspace(-n_y * pixel_pitch_y / 2,
                        n_y * pixel_pitch_y / 2, n_y)
        self.complex_mask = np.exp(1j * self.get_phase(cgh_height, n))
        self.X, self.Y = np.meshgrid(x, y)
        alpha = np.arange(-self.X.shape[1]/2, self.X.shape[1]/2, 1)/((self.X[0, 1] - self.X[0, 0]) * self.X.shape[1])
        beta = np.arange(-self.Y.shape[0]/2, self.Y.shape[0]/2, 1)/((self.Y[1, 0] - self.Y[0, 0]) * self.Y.shape[0])
        self.alpha, self.beta = np.meshgrid(alpha, beta)
        self.gamma = np.sqrt(1 - self.alpha ** 2 - self.beta ** 2)
        self.R_strich = self.z / self.gamma
        self.c = self.gamma * np.exp(1j * self.k * self.R_strich) / \
            (1j * self.wavelength * self.R_strich)
        self.hemisphere_constant = self.gamma*np.exp(1j*self.k*self.z)/(1j*self.wavelength*self.z)
        
    def load_height(self, X, Y, Z, n=1.502, tile=(1, 1)):
        """
        Imports a computer-generated hologram (CGH) from a given path.
    
        Parameters
        ----------
        path : str
            Path to the image file containing the CGH height map.
        height : float
            Height scaling factor.
        pixel_pitch_x : float
            Pixel pitch in the x-direction.
        pixel_pitch_y : float
            Pixel pitch in the y-direction.
        n : float, optional
            Refractive index of the CGH medium. Default is 1.502.
        tile : tuple of int, optional
            Amount of tiling along the x and y axes. Default is (1,1).
    
        Returns
        -------
        """
        h_image = Z
        cgh_height = h_image
        cgh_height = np.tile(cgh_height, tile)
        self.complex_mask = np.exp(1j * self.get_phase(cgh_height, n))
        self.X, self.Y = X, Y
        alpha = np.arange(-self.X.shape[1]/2, self.X.shape[1]/2, 1)/((self.X[0, 1] - self.X[0, 0]) * self.X.shape[1])
        beta = np.arange(-self.Y.shape[0]/2, self.Y.shape[0]/2, 1)/((self.Y[1, 0] - self.Y[0, 0]) * self.Y.shape[0])
        self.alpha, self.beta = np.meshgrid(alpha, beta)
        self.gamma = np.sqrt(1 - self.alpha ** 2 - self.beta ** 2)
        self.R_strich = self.z / self.gamma
        self.c = self.gamma * np.exp(1j * self.k * self.R_strich) / \
            (1j * self.wavelength * self.R_strich)
        self.hemisphere_constant = self.gamma*np.exp(1j*self.k*self.z)/(1j*self.wavelength*self.z)
        

    def add_illumination_profile(self, w_0 = 1.57, dist = 5000):
        r = np.sqrt(self.X**2+self.Y**2)
        illumination = self.k*r**2/(2*dist)
        self.complex_mask = self.complex_mask * np.exp(-1j*illumination)
    
    def propagate_to_farfield_plane(self):
        """
        Propagates internal field to plane at given distance

        """
        #todo check if complex mask is defined

        farfield = np.fft.fft2(self.complex_mask) 
        farfield = np.fft.fftshift(farfield) * self.c
        #print("Farfield image calculated")
        x_ff = self.z * self.alpha / self.gamma
        y_ff = self.z * self.beta / self.gamma
        self.farfield_plane = farfield
        self.farfield_x, self.farfield_y = x_ff, y_ff
        
    
    def propagate_to_farfield_hemisphere(self):
        """
        Propagates internal field to hemisphere at given distance

        """
        #todo check if complex mask is defined

        farfield = np.fft.fft2(self.complex_mask) * self.hemisphere_constant
        farfield = np.fft.fftshift(farfield)
        #print("Farfield image calculated")
        self.farfield = farfield

    
    def convolute_gauss(self, X, Y, field, sigma):
        pixel_pitch_x = X[1] - X[0]
        pixel_pitch_y = Y[1] - Y[0]
        x = np.linspace(-3*sigma, 3*sigma, int(6*sigma/pixel_pitch_x))
        y = np.linspace(-3*sigma, 3*sigma, int(6*sigma/pixel_pitch_y))
        gridX, gridY = np.meshgrid(x, y)
        r = np.sqrt(gridX**2+gridY**2)
        gaussian = np.exp(-1/2*(r/sigma)**2)
        return convolve2d(field, gaussian, mode="same")
    
    def inverse_propagation(self):
        nearfield = np.fft.ifft2( np.fft.ifftshift(self.farfield/self.hemisphere_constant))
        self.complex_mask = nearfield
        
    def set_lens(self, radius_of_curvature=(100, 100), conical_constant=(0, 0), refr_index=1.502):
        """
        Set internal phase profile to given Lens

        Parameters
        ----------
        radius_of_curvature : TYPE, optional
            DESCRIPTION. The default is (100, 100).
        conical_constant : TYPE, optional
            DESCRIPTION. The default is (0, 0).
        lens_diameter : TYPE, optional
            DESCRIPTION. The default is (100, 100).
        refr_index : TYPE, optional
            DESCRIPTION. The default is 1.502.

        Returns
        -------
        None.

        """
        cgh_height = self.square_sag_profile(
            radius_x=radius_of_curvature[0] , 
            radius_y=radius_of_curvature[1] ,
            K_x=conical_constant[0], K_y=conical_constant[1])
        self.complex_mask = np.exp(-1j * self.get_phase(cgh_height, n=refr_index))
              

    def apply_aperture(self, diameter=(100, 100)):
        aperture = np.zeros_like(self.complex_mask)
        mask = (self.X > -diameter[0] / 2) & (self.X < diameter[0] / 2) & (
            self.Y > -diameter[1] / 2) & (self.Y < diameter[1] / 2)
        #print(mask)
        aperture[mask] = 1
        self.complex_mask = self.complex_mask * aperture

    def show_grid(self, x, y, val_grid):
        plt.pcolormesh(x, y, np.abs(val_grid), cmap="gray")
        plt.gca().set_aspect('equal')
        plt.show()
