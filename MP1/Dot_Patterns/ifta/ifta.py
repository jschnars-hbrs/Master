# -*- coding: utf-8 -*-
"""
Created on Sun Jul 14 15:08:32 2024

@author: Elias
"""
from harvey_propagator_v3 import Simulator
import numpy as np
import matplotlib.pyplot as plt
import sys
from PyQt5.QtWidgets import QApplication, QFileDialog
from PIL import Image
from scipy.interpolate import interpn, griddata
from scipy.spatial import cKDTree
import imageio
import os
from scipy.ndimage import gaussian_filter

def select_image_path():
    # Initialize the PyQt application
    app = QApplication(sys.argv)
    
    # Open a QFileDialog to select an image
    file_dialog = QFileDialog()

    file_path = file_dialog.getOpenFileName(None, "Select Image", "", "Image Files (*.png *.jpg *.jpeg *.bmp *.gif)")[0]
    # Exit the app after selection
    app.quit()
    return file_path

def select_folder_path():
    # Initialize the PyQt application
    app = QApplication(sys.argv)
    
    # Open a QFileDialog to select an image
    file_dialog = QFileDialog()
    folder_path = QFileDialog.getExistingDirectory(None, "Select Folder Containing Images")
    # Exit the app after selection
    app.quit()
    return folder_path

def load_and_convert_image(image_path):
    # Open the image using PIL
    image = Image.open(image_path)
    
    # Check if the image is grayscale by checking the mode
    if image.mode != 'L':
        image = image.convert('L')  # Convert to grayscale
    # Convert the image to a numpy array for displaying with matplotlib
    return np.array(image)

def project_plane_to_hemisphere(plane, diameter_x, diameter_y, alpha, beta, z):
    """
    

    Parameters
    ----------
    plane : 2d np array of shape (m,n)
        equidistantly sampled field on plane to be propagated back to hemisphere
    alpha: 2d np array of shape (m,n)
        regular grid of direction cosines alpha to backproject to
    beta: 2d np array of shape (m,n)
        regular grid of direction cosines beta to backproject to 
    
    Returns
    -------
    field on hemisphere as a function of direction cosines alpha and beta

    """
    x = np.linspace(-diameter_x/2, diameter_x/2, plane.shape[1])
    y = np.linspace(-diameter_y/2, diameter_y/2, plane.shape[0])
    X,Y = np.meshgrid(x,y)
    alpha_input = X/np.sqrt(X**2+Y**2+z**2) 
    beta_input = Y/np.sqrt(X**2+Y**2+z**2) 
    gamma = np.sqrt(1-alpha_input**2-beta_input**2)
    plane = plane/(gamma) #
    input_points = np.asarray((alpha_input.flatten(), beta_input.flatten())).transpose()
    output_points = (alpha, beta)
    
    regular_hemi_field = griddata(input_points, plane.flatten(), output_points, method="nearest")

    #from scipy.spatial import cKDTree
#
    #tree = cKDTree(input_points)
#
    ## output_points in Nx2-Form bringen
    #output_points_2d = np.column_stack((output_points[0].ravel(), output_points[1].ravel()))
#
    ## Nächsten Nachbarn suchen
    #_, idx = tree.query(output_points_2d, k=1)
#
    ## Werte zuordnen
    #regular_hemi_field = plane.flatten()[idx]
#
    ## Falls du wieder die gleiche 2D-Form brauchst:
    #regular_hemi_field = regular_hemi_field.reshape(output_points[0].shape)

    plt.pcolormesh(alpha, beta, regular_hemi_field, cmap = "gray")


    return regular_hemi_field
    





def load_target():
    filepath = select_image_path()
    image = load_and_convert_image(filepath)
    return image

def generate_int(d_x, d_y, ill_diam_x, ill_diam_y, cospower, target_resolution = (1024,1024)):
    intensity = np.zeros(target_resolution)
    TARGET_X = np.linspace(-d_x/2, d_x/2, target_resolution[0])
    TARGET_Y = np.linspace(-d_y/2, d_y/2, target_resolution[1])
    TARGET_X, TARGET_Y = np.meshgrid(TARGET_X, TARGET_Y)
    mask = (TARGET_X > -ill_diam_x / 2 ) & (TARGET_X < ill_diam_x / 2) & (
                TARGET_Y > -ill_diam_y / 2) & (TARGET_Y < ill_diam_y/2)
            #print(mask)
    intensity[mask] = (np.cos(np.arctan(TARGET_X[mask]/1e6))**cospower+np.cos(np.arctan(TARGET_Y[mask]/1e6))**cospower)/2
    #plt.imshow(intensity)
    return intensity

def run_ifta(target_intensity, wavelength = 0.94, distance = 1e6, target_diameter_x = 1e5, target_diameter_y = 1e5, n_its = 1e3, cont = True):
    #create simulator object, load target field, set grids
    sim = Simulator(wavelength = wavelength, z = distance)
    sim.set_grids_from_n_pixels(target_diameter=(target_diameter_x, target_diameter_y), n_pixels= (target_intensity.shape[0], target_intensity.shape[1]))
    # sicherstellen, dass target_intensity die gleiche Shape wie sim.alpha hat
   
    target_intensity_hemi = project_plane_to_hemisphere(target_intensity, target_diameter_x, target_diameter_y, sim.alpha, sim.beta, sim.z)
    illumination_intensity = np.ones_like(target_intensity_hemi)

    #initial iteration with random phase:
    #init_phase = np.random.rand(*illumination_intensity.shape)*2*np.pi
    init_phase = np.zeros_like(illumination_intensity)  # Set initial phase to zero
    sim.complex_mask = illumination_intensity*np.exp(1j*init_phase)    
    sim.phase_mask = np.angle(sim.complex_mask)
    for n in range (0,int(n_its)):
        if cont:
            alpha = np.exp(4* n / (n_its) -4)  
        else:
            alpha = 1
        old_complex_mask = sim.complex_mask.copy()
        
        sim.propagate_to_farfield_hemisphere()
        sim.farfield = (target_intensity_hemi * alpha + np.abs(sim.farfield)*(1-alpha) ) * np.exp(1j*np.angle(sim.farfield))
        sim.inverse_propagation()
        if cont:
            amp = np.abs(sim.complex_mask)
            mask = (amp < 0.01*amp.max())
            sim.phase_mask += np.angle(sim.complex_mask * np.conj(old_complex_mask))
            sim.phase_mask[mask] = np.angle(old_complex_mask[mask])  # Use old phase where amplitude is low
            sim.phase_mask = np.clip(sim.phase_mask, 0, 8*np.pi)
            unfiltered_phase = sim.phase_mask.copy()
            sim.phase_mask = gaussian_filter(sim.phase_mask, sigma=2)
            sim.complex_mask = illumination_intensity * np.exp(1j * sim.phase_mask)
        else:
            sim.phase_mask = np.angle(sim.complex_mask)
            sim.complex_mask = illumination_intensity * np.exp(1j * sim.phase_mask)
        print(f"Iteration {n+1} completed.")
    print("Max phase:", np.max(np.abs(sim.phase_mask)))
    print("Min phase:", np.min(np.abs(sim.phase_mask)))
    norm_phase_mask = (sim.phase_mask - np.min(sim.phase_mask)) / (np.max(sim.phase_mask) - np.min(sim.phase_mask))
    if cont:
        phase = np.angle(np.exp(1j * unfiltered_phase))
    else:
        phase = np.angle(np.exp(1j * sim.phase_mask))
    sim.complex_mask = illumination_intensity * np.exp(1j * phase)
    #final propagation to show results on plane
    sim.propagate_to_farfield_plane()


        
    x, y, results = sim.resample(
        resampled_field_resolution=(512, 512),
        resampled_field_size=(5e5,5e5), interpolation = "nearest")



    fig, ax = plt.subplots(1,3)
    ax[0].pcolormesh(x/1e3, y/1e3, np.abs(results)**2)
    ax[0].set_title("Intensity on  FF plane")
    ax[1].imshow(phase, cmap="gray")
    ax[1].set_title("Phase on DOE plane")
    ax[2].imshow(sim.phase_mask, cmap="gray")
    ax[2].set_title("Height on DOE plane")
    #plt.gca().set_aspect("equal")
    plt.show()
    # # Normalize the array to the range [0, 1]
    phase_normalized = (phase - np.min(phase)) / (np.max(phase) - np.min(phase)) * 2**16
    phase_normalized = phase_normalized.astype(np.uint16)
    dimensions = sim.x.max() - sim.x.min(), sim.y.max() - sim.y.min()
    return phase_normalized, dimensions

def add_padding(image, padding_winddow = (2,2)):
    """
    Adds padding to the image.
    
    Parameters:
    image (numpy.ndarray): The input image array.
    padding_winddow (tuple): The amount of padding to add to each side of the image.
    
    Returns:
    numpy.ndarray: The padded image array.
    """
    return np.pad(image, ((int(padding_winddow[0]*image.shape[0]), int(padding_winddow[0]*image.shape[0])), (int(padding_winddow[1]*image.shape[1]), int(padding_winddow[1]*image.shape[1]))), mode='constant', constant_values=0)

if __name__ == "__main__":
    #constants
    wavelength = 0.94 #um
    distance = 1e6 #um, propagation distance for CGH
    n_its = 500 #number of IFTA iterations
    target_diameter_x = 1.15e6*2 #um
    target_diameter_y = 0.83e6*2 #um
    whole_cgh_size = 1e3,1e3 #um
    use_folder = False #whether to select a folder or a single image
    path = None
    # Get the folder path from the user

    if not use_folder:
        folder_path = select_image_path()
        # Load and process the image
        target_intensity = load_and_convert_image(folder_path)
        target_intensity = add_padding(target_intensity, padding_winddow = (0.5,0.5))
        phase_normalized, dimensions = run_ifta(target_intensity, wavelength, distance, target_diameter_x, target_diameter_y, n_its, cont = False)
        n_x, n_y = int(whole_cgh_size[0]//dimensions[0]), int(whole_cgh_size[1]//dimensions[1])
        #phase_tiled = np.tile(phase_normalized, (n_x,n_y))
        # Save the processed image with a new name
        output_file_name = f"test_wo_gaussian.png"
        output_file_path = os.path.join(os.path.dirname(folder_path), output_file_name)
        imageio.imwrite(output_file_path, phase_normalized)
        sys.exit()
    else:
        folder_path = select_folder_path()
    # Process all images in the folder
        imgs = []
        for file_name in os.listdir(folder_path):
            if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                file_path = os.path.join(folder_path, file_name)
                target_intensity = load_and_convert_image(file_path)
                target_intensity = add_padding(target_intensity, padding_winddow = (6,6))
                phase_normalized, dimensions = run_ifta(target_intensity, wavelength, distance, target_diameter_x, target_diameter_y, n_its, cont = False)
                n_x, n_y = int(whole_cgh_size[0]//dimensions[0]), int(whole_cgh_size[1]//dimensions[1])
                phase_tiled = np.tile(phase_normalized, (1,1))#(n_x, n_y))
                imgs.append(phase_tiled)
            break
        # Save the processed image with a new name
        combined_image = np.hstack(imgs)
        output_file_name = f"processed_new_new.png"
        output_file_path = os.path.join(folder_path, output_file_name)
        imageio.imwrite(output_file_path, combined_image)
