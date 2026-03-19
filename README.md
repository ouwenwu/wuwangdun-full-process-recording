# wuwangdun-full-process-recording
This repository provides code, documentation, and workflows for dynamic archaeological excavation recording using a portable LiDAR–camera mapping system. Based on the Wuwangdun case study, it supports spatial data acquisition, registration, reconstruction, and full-process 3D documentation.
![overall framework](images/system_architecture.png)

## Data Collection And Data Process

Using our device, panoramic images and the corresponding LiDAR point clouds can be directly acquired.

### Lidar Data

![image-20260319200934196](./images/lidar_data.png)

### Video Data

The INSV files can be exported as MP4 video files using any official version of Insta360 Studio.

![image-20260319201045766](./images/video_data.png)

### Data Process

We provide a preprocessing executable that integrates part of our software processing pipeline.https://drive.google.com/file/d/17XkFOU07x04C8FZQalNtyT_iCPaAaRY2/view?usp=sharing

#### First, extract frames from the panoramic video.

![image-20260319201431576](./images/get_video_frame.png)

#### After frame extraction, the pose of each panoramic image can be obtained from the LiDAR poses through time synchronization.

![image-20260319201647302](./images/time_sync.png)

### Dynamic Object Removal

1. Use the `project_pano_image` function in `pano_mapping_tools.py` to project panoramic images into perspective images.
2. For each projected image, use SAM3 to segment moving objects such as pedestrians and the device itself.https://github.com/facebookresearch/sam3#
3. Use the `get_panoramic_from_perspective_mask` function in `pano_mapping_tools.py` to project the masks from the perspective images back onto the panoramic images.

### 3D Reconstruction

1. Use `points_2_dem.py` to generate a DSM from the point cloud.
2. Generate a 3D model from the point cloud using Poisson reconstruction.https://github.com/mkazhdan/PoissonRecon

### Generating Orthophotos and 3D Models

We used Agisoft Metashape Professional 2.1 to generate orthophotos and textured 3D models from the panoramic image poses, together with the masks, DSM, and untextured 3D model.

