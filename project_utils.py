import os
import cv2
import numpy as np
from sklearn.metrics import pairwise_distances_argmin

def load_paths_and_labels(base_path, folder_names, set_type="Dataset"):
    """
    Scans specified category folders to collect image file paths and their numerical labels.

    Iterates through a list of folder names within a base directory, collects all valid 
    image files (.jpg, .jpeg, .png), and maps each image to an integer label corresponding 
    to its folder's index.

    Parameters:
    ----------
    base_path : str
        The root directory containing the category folders.
    folder_names : list of str
        The names of the subdirectories (categories) to scan.
    set_type : str, optional
        A descriptive name for the dataset subset (e.g., 'Train', 'Test') used for logging. 
        Default is "Dataset".

    Returns:
    --------
    paths : list of str
        A list of absolute or relative file paths to the found images.
    labels : list of int
        A list of integer labels mapping each image back to its category index.
    """

    paths = []
    labels = []
    
    print(f"Loading {set_type} paths...")
    
    for label_idx, folder in enumerate(folder_names):
        category_path = os.path.join(base_path, folder)
        
        if os.path.exists(category_path):
            images = [
                os.path.join(category_path, f) 
                for f in os.listdir(category_path) 
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ]
            paths.extend(images)
            labels.extend([label_idx] * len(images))
        else:
            print(f"WARNING: Folder {category_path} not found!")
            
    print(f"-> {set_type} completed: {len(paths)} images ready.")
    return paths, labels

def extract_dense_multiscale_sift(image_path, stride=8, keypoint_size=16, num_scales=4):
    """
    Extracts SIFT descriptors in a dense and multiscale manner from an image.
    
    Generates a regular grid of keypoints across multiple image resolutions,
    computes SIFT descriptors for each point, and maps the final coordinates
    back to the original dimensions of the image. Uses a geometric safe cage 
    (no padding) to ensure descriptors stay within bounds.

    Parameters:
    ----------
    image_path : str
        The path to the input image file.
    stride : int, optional
        The step size (in pixels) for the dense grid. Default is 8.
    keypoint_size : int, optional
        The size of the SIFT patch for each keypoint. Default is 16.
    num_scales : int, optional
        The number of pyramid levels (scales) to process. Default is 4.

    Returns:
    --------
    final_des : numpy.ndarray
        Array containing all extracted SIFT descriptors (128-dim each).
    final_kp : numpy.ndarray
        Array containing the (X, Y) coordinates mapped back to the original scale.
    (orig_height, orig_width) : tuple
        The height and width of the original input image.
    """

    img = cv2.imread(image_path)
    if img is None:
        return None, None, None
        
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    orig_height, orig_width = gray.shape[:2]
    
    radius = keypoint_size // 2
    sift = cv2.SIFT_create()
    
    all_des = []
    all_kp_coords = []
    
    for s in range(num_scales):
        factor = 1.0 / (2 ** s)
        
        if s > 0:
            sub_gray = cv2.resize(gray, (0, 0), fx=factor, fy=factor, interpolation=cv2.INTER_LINEAR)
        else:
            sub_gray = gray
          
        h, w = sub_gray.shape[:2]
        
        limit_left = radius
        limit_right = w - radius
        limit_top = radius
        limit_bottom = h - radius
        
        keypoints = []
        
        for y in range(limit_top, limit_bottom + 1, stride):
            for x in range(limit_left, limit_right + 1, stride):
                keypoints.append(cv2.KeyPoint(float(x), float(y), size=keypoint_size))
        
        if not keypoints: 
            continue
            
        kp, des = sift.compute(sub_gray, keypoints)
        
        if des is not None:
            coords_in_sub = np.array([p.pt for p in kp])
            coords_orig = coords_in_sub / factor
            
            all_des.append(des)
            all_kp_coords.append(coords_orig)
            
    if all_des:
        final_des = np.vstack(all_des)
        final_kp = np.vstack(all_kp_coords)
    else:
        final_des = np.array([])
        final_kp = np.array([])
    
    return final_des, final_kp, (orig_height, orig_width)

def extract_all_features(paths, sift_config):
    """
    Extracts dense multiscale SIFT features for a collection of image paths.

    Iterates through a list of image file paths and applies dense multiscale SIFT 
    extraction using parameters specified in a configuration dictionary. It compiles 
    the resulting descriptors, keypoint coordinates, and original image shapes 
    into a structured dictionary map.

    Parameters:
    ----------
    paths : list of str
        A list of file paths to the images that need feature extraction.
    sift_config : dict
        A dictionary containing the configuration parameters for SIFT extraction. 
        Must include the keys: 'stride' (int), 'keypoint_size' (int), and 'num_scales' (int).

    Returns:
    --------
    all_features : dict
        A nested dictionary where each key is an image path from `paths`, and the value 
        is a dictionary with the following keys:
        - 'des' (numpy.ndarray): The extracted 128-dimensional SIFT descriptors.
        - 'kp' (numpy.ndarray): The (X, Y) coordinates of the keypoints scaled to the original image.
        - 'shape' (tuple): The original (height, width) dimensions of the image.
    """
    all_features = {}

    stride = sift_config['stride']
    keypoint_size = sift_config['keypoint_size']
    num_scales = sift_config['num_scales']
    
    for path in paths:
        des, kp, shape = extract_dense_multiscale_sift(
            path, 
            stride=stride, 
            keypoint_size=keypoint_size, 
            num_scales=num_scales
        )
        
        all_features[path] = {'des': des, 'kp': kp, 'shape': shape}
    return all_features

def sample_descriptors(all_features, max_descriptors=100000):
    """
    Aggregates descriptors from all images and samples a maximum specified subset.

    Combines valid SIFT feature matrices from a dictionary of extracted features 
    into a single matrix. If the total number of descriptors exceeds `max_descriptors`, 
    it randomly selects a non-repeating subset to cap the size for downstream tasks 
    like codebook training (e.g., K-Means).

    Parameters:
    ----------
    all_features : dict
        A dictionary where keys represent image identifiers and values are dictionaries 
        containing an extracted descriptor array under the key 'des'.
    max_descriptors : int, optional
        The maximum number of descriptor vectors to return. Default is 100000.

    Returns:
    --------
    matrix : numpy.ndarray
        A 2D array of shape (N, 128) containing the aggregated and potentially 
        downsampled SIFT descriptors.

    Raises:
    -------
    ValueError
        If no valid descriptor arrays are found across any of the images.
    """

    print("Collecting extracted descriptors for sampling...")
    
    valid_descriptors = [data['des'] for data in all_features.values() if data['des'] is not None]
    
    if not valid_descriptors:
        raise ValueError("No valid descriptors found for sampling.")
        
    matrix = np.vstack(valid_descriptors)
    
    if matrix.shape[0] > max_descriptors:
        print(f"Sampling {max_descriptors} descriptors out of {matrix.shape[0]} total...")
        indices = np.random.choice(matrix.shape[0], max_descriptors, replace=False)
        matrix = matrix[indices, :]
    else:
        print(f"The total number of descriptors ({matrix.shape[0]}) is less than or equal to the requested maximum. No sampling applied.")
        
    return matrix

def clean_visual_vocabulary(descriptors_matrix, vocabulary, std_multiplier=2.0):
    """
    Filters out overly frequent 'stop-words' from a visual vocabulary.

    Assigns input descriptors to their nearest visual words (cluster centers) to compute
    the activation frequency of each word. Identifies and removes visual words whose 
    frequencies exceed a statistical threshold (mean + multiplier * standard deviation), 
    as these words lack discriminative power for classification.

    Parameters:
    ----------
    descriptors_matrix : numpy.ndarray
        A 2D array of sample descriptors used to calculate word frequencies.
    vocabulary : numpy.ndarray
        The initial visual vocabulary matrix (codebook) of shape (K, descriptor_dim).
    std_multiplier : float, optional
        The multiplier for the standard deviation to establish the upper cut-off threshold. 
        Default is 2.0.

    Returns:
    --------
    cleaned_vocabulary : numpy.ndarray
        The filtered visual vocabulary matrix with the non-discriminative stop-words removed.
    """

    print("Assigning descriptors to visual words to compute frequencies...")
    visual_words = pairwise_distances_argmin(descriptors_matrix, vocabulary)
    
    histogram = np.bincount(visual_words, minlength=vocabulary.shape[0])
    
    ordered_indices = np.argsort(histogram)[::-1]
    sorted_histogram = histogram[ordered_indices]
    sorted_vocabulary = vocabulary[ordered_indices]
    
    mean_freq = np.mean(sorted_histogram)
    std_freq = np.std(sorted_histogram)
    threshold = mean_freq + (std_multiplier * std_freq)
    
    print(f"Mean freq: {mean_freq:.2f} | Std dev: {std_freq:.2f} | Threshold: {threshold:.2f}")
    
    discarded_indices = np.where(sorted_histogram > threshold)[0]
    print(f"Removing {len(discarded_indices)} stop-words...")
    
    cleaned_vocabulary = np.delete(sorted_vocabulary, discarded_indices, axis=0)
    
    return cleaned_vocabulary

def extract_bovw_histograms(image_paths, all_features, vocabulary):
    """
    Generates normalized Bag-of-Visual-Words (BoVW) histograms for a set of images.

    For each image, maps its extracted descriptors to the nearest visual words in the 
    provided vocabulary. It builds a frequency histogram of these visual words and applies 
    L2 normalization to ensure the representation remains invariant to image scale or 
    the total number of keypoints.

    Parameters:
    ----------
    image_paths : list of str
        A list of file paths identifying the images to process.
    all_features : dict
        A dictionary indexed by image path, containing pre-extracted features including 
        the descriptor array under the key 'des'.
    vocabulary : numpy.ndarray
        The visual vocabulary matrix (codebook) of shape (K, descriptor_dim).

    Returns:
    --------
    X : numpy.ndarray
        A 2D array of shape (num_images, K) containing the normalized BoVW histogram vectors, 
        ready for classifier training or evaluation.
    """

    normalized_histograms = []
    vocab_size = vocabulary.shape[0]
    
    for path in image_paths:
        des = all_features[path]['des']
        
        if des is None or len(des) == 0:
            print(f" Warning: No descriptors found for image {path}. Assigning zero vector.")
            normalized_histograms.append(np.zeros(vocab_size))
            continue
            
        visual_words = pairwise_distances_argmin(des, vocabulary)
        absolute_histogram = np.bincount(visual_words, minlength=vocab_size)
        
        norm = np.linalg.norm(absolute_histogram)
        normalized_histogram = absolute_histogram / (norm + 1e-7)
        
        normalized_histograms.append(normalized_histogram)
            
    X = np.vstack(normalized_histograms)
    return X

def compute_spm_histograms(path, all_features, visual_vocabulary):
    """
    Computes a Spatial Pyramid Matching (SPM) histogram for a single image.

    Partitions the image grid into increasingly fine sub-regions over three pyramid 
    levels (1x1, 2x2, 4x4 cells). Keypoints are mapped to their corresponding spatial 
    cells, their visual words are counted via histogram bincounts, weighted by level 
    importance, concatenated, and L1-normalized to produce a final 21*K dimensional 
    spatial descriptor.

    Parameters:
    ----------
    path : str
        The unique file path identifying the target image within the feature dictionary.
    all_features : dict
        The global feature dictionary containing pre-extracted SIFT data, mapping the 
        `path` to another dictionary with keys: 'des' (descriptors), 'kp' (coordinates), 
        and 'shape' (height, width).
    visual_vocabulary : numpy.ndarray
        The visual vocabulary matrix (codebook) of shape (K, descriptor_dim).

    Returns:
    --------
    final_spatial_vector : numpy.ndarray
        A 1D array of shape (21 * K,) representing the L1-normalized spatial pyramid 
        representation of the image.
    """

    des = all_features[path]['des']
    kp_coords = all_features[path]['kp']
    
    K = visual_vocabulary.shape[0]
    
    if des is None or len(des) == 0:
        print(f" Warning: No descriptors found for image {path}. Assigning zero vector.")
        return np.zeros(21 * K)

    height, width = all_features[path]['shape']

    appeared_visual_words = pairwise_distances_argmin(des, visual_vocabulary)

    x_coords = kp_coords[:, 0]
    y_coords = kp_coords[:, 1]

    all_histograms = []

    for l in range(3):
        num_cells_per_side = 2 ** l
        cell_width = width / num_cells_per_side
        cell_height = height / num_cells_per_side

        if l == 0:
            weight = 0.25
        elif l == 1:
            weight = 0.25
        else:
            weight = 0.50

        column_indexes = (x_coords // cell_width).astype(int)
        row_indexes = (y_coords // cell_height).astype(int)

        max_index = num_cells_per_side - 1
        column_indexes = np.clip(column_indexes, 0, max_index)
        row_indexes = np.clip(row_indexes, 0, max_index)

        for i in range(num_cells_per_side):
            for j in range(num_cells_per_side):
                
                cell_mask = (row_indexes == i) & (column_indexes == j)
                cell_words = appeared_visual_words[cell_mask]

                absolute_histogram = np.bincount(cell_words, minlength=K).astype(float)

                all_histograms.append(absolute_histogram * weight)

    final_spatial_vector = np.concatenate(all_histograms)

    l1_norm = np.sum(final_spatial_vector)
    if l1_norm > 0:
        final_spatial_vector = final_spatial_vector / l1_norm
        
    return final_spatial_vector


def extract_spm_histograms(image_paths, all_features, visual_vocabulary):
    """
    Extracts Spatial Pyramid Matching (SPM) histograms for a collection of images.

    Iterates through a list of image paths, computes the multi-level weighted 
    spatial pyramid representation for each image using its pre-extracted features, 
    and stacks the individual vectors into a single feature matrix.

    Parameters:
    ----------
    image_paths : list of str
        A list of file paths identifying the images to process.
    all_features : dict
        The global feature dictionary containing pre-extracted SIFT data, keypoint 
        coordinates, and image shapes.
    visual_vocabulary : numpy.ndarray
        The visual vocabulary matrix (codebook) of shape (K, descriptor_dim).

    Returns:
    --------
    X : numpy.ndarray
        A 2D array of shape (num_images, 21 * K) containing the stacked, 
        normalized SPM feature vectors ready for classification.
    """

    X_list = []

    for path in image_paths:
        super_vector = compute_spm_histograms(path, all_features, visual_vocabulary)
        X_list.append(super_vector)

    X = np.vstack(X_list)
    return X
  
def compute_intersection_kernel(X_A, X_B):
    """
    Computes the Histogram Intersection kernel matrix.
    
    If X_A and X_B are the same (e.g., Train vs Train), it returns an N x N square matrix.
    If X_A is the Test set (M samples) and X_B is the Train set (N samples), 
    it returns an M x N matrix.
    
    Args:
        X_A (numpy.ndarray): First matrix of descriptors (M samples x Features).
        X_B (numpy.ndarray): Second matrix of descriptors (N samples x Features).
        
    Returns:
        kernel_matrix (numpy.ndarray): The computed Histogram Intersection matrix (M x N).
    """
    num_samples_A = X_A.shape[0]
    num_samples_B = X_B.shape[0]

    kernel_matrix = np.zeros((num_samples_A, num_samples_B))

    for i in range(num_samples_A):
        intersections = np.minimum(X_A[i], X_B)
        kernel_matrix[i, :] = np.sum(intersections, axis=1)

    return kernel_matrix
