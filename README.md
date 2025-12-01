# Leveraging Conditional Dependence for Efficient World Model Denoising (CsDreamer)




This is the official implementation of the NeurIPS 2025 paper: **Leveraging Conditional Dependence for Efficient World Model Denoising**.

[[**Paper**](https://openreview.net/pdf?id=4pe5ZNNJyG)] | [[**NeurIPS Virtual Poster Page**](https://neurips.cc/virtual/2025/loc/san-diego/poster/119915)]



## 📝 TL;DR



Effective denoising is critical for managing complex visual inputs contaminated with noisy distractors in model-based reinforcement learning (RL). We introduce **CsDreamer**, which builds upon **CsRSSM**—a world model that incorporates collider structures to explicitly capture the conditional dependence between task-relevant and task-irrelevant components. By leveraging this dependence and a decoupling regularization, CsDreamer accurately infers a task-relevant state space, significantly improving learning efficiency and robustness against complex visual distractors.



## 🖼️ Poster 



<div align="center"> <img src="assets/CsDreamer_poster.png" width="100%"> </div>


## 📂 Key File Descriptions

  

  - **`configs.yaml`**: Contains the configuration parameters for CsDreamer.
  - **`envs/`**: Implements environment wrappers for training.
  - **`datasets/driving_car_16`**: Contains the 16 driving car videos for the Kinetics background task to ensure reproducibility following the setup from [TIA repository](https://github.com/kyonofx/tia).
  - **`dreamer.py`**: Serves as the main entry point of the program, implementing workflows such as training, sampling, and other essential processes.
  - **`models.py`**: Implements the core training code.
  - **`networks.py`**: Implements the corresponding CsRSSM structure in the `RSSM` class.




## 🛠️ Installation

  

  1. **Clone the repository:**

     
     ``` bash
     git clone https://github.com/Zhang-Shaowei/CsDreamer.git
     cd CsDreamer
     ```

  2. **Create a virtual environment and install dependencies:**

     ``` bash
     conda create -n csdreamer python=3.8
     conda activate csdreamer
     pip install -r requirements.txt
     pip install gym==0.19.0
     ```

  

 ## 🏃 Training

  
  

  ### 1. DMC + CB: DMC with Colorful Backgrounds (DAVIS)

  

  To train on DMC tasks with **Colorful Video Backgrounds** (using the DAVIS dataset).

  **Prerequisites:**

  - Download the [DAVIS-2017-trainval-480p dataset](https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip) and extract it.

  Run Training:

  Note: Please replace `<PATH_TO_DAVIS>` with the actual path to your `DAVIS/JPEGImages/480p` directory.

  ``` bash
  python dreamer.py \
      --configs dmc_vision_bg \
      --task dmcbg_walker_run \
      --logdir ./logdir/dmc_color_walker_run \
      --datapath <PATH_TO_DAVIS> \
      --seed 0
  ```

  

   ### 2. DMC + GB: DMC with Gray Backgrounds (Kinetics / TIA Setup)

  

  To train on DMC tasks with **Gray Video Backgrounds**, we strictly follow the setup from [TIA repository](https://github.com/kyonofx/tia), which utilizes a specific subset of the Kinetics 400 dataset.

  **Prerequisites:**

  - **Data Source:** We use only the **16 videos** from the "driving car" class that **begin with the letter 'A'**. The original Google Drive link provided by the [TIA repository](https://github.com/kyonofx/tia) is currently invalid. For reproducibility and convenience, we have directly included these 16 video files in the `datasets/driving_car_16` directory of this repository. 

  - **Need ffmpeg**:
    ```
    apt install ffmpeg
    ```

  **Run Training:**
  
   Note: The command below uses the default path `datasets/driving_car_16`. If you move the data, please replace it with your actual path.


  ``` bash
  python dreamer.py \
      --configs dmc_vision_tia_driving \
      --task dmctiadriving_walker_run \
      --logdir ./logdir/dmc_gray_walker_run \
      --video_dir ./datasets/driving_car_16 \
      --seed 0
  ```

### 3. CARLA



To train on the autonomous driving task, we use the **CARLA 0.9.6** simulator.

**Prerequisites:**

- **Install CARLA:** We use **CARLA 0.9.6**. You can download [CARLA_0.9.6.tar.gz](https://tiny.carla.org/carla-0-9-6-linux) from the [official release page](https://github.com/carla-simulator/carla/releases/tag/0.9.6/).
  - Note: For detailed installation instructions, you can also refer to the guides in  [CARLA official instructions](https://carla.readthedocs.io/en/0.9.6/getting_started/), [DBC](https://github.com/facebookresearch/deep_bisim4control) or [Iso-Dream](https://github.com/panmt/Iso-Dream).
- **Setup:** Extract the downloaded package to a folder (e.g., `./CARLA_0.9.6`).

**Environment Setup:** Before running the agent, you must add the CARLA Python API to your `PYTHONPATH`. Run the following commands in your terminal (replace `<PATH_TO_CARLA_ROOT>` with your actual installation path):


``` bash
export CARLA_ROOT=<PATH_TO_CARLA_ROOT>

export PYTHONPATH=$PYTHONPATH:$CARLA_ROOT/PythonAPI
export PYTHONPATH=$PYTHONPATH:$CARLA_ROOT/PythonAPI/carla
export PYTHONPATH=$PYTHONPATH:$CARLA_ROOT/PythonAPI/carla/dist/carla-0.9.6-py3.5-linux-x86_64.egg
```

**Run Training:**

1. **Start the CARLA Server:** Open a terminal and launch the simulator server:


   ``` bash
   cd $CARLA_ROOT
   ./CarlaUE4.sh -fps 20 -opengl
   ```

2. **Run CsDreamer:** Open a new terminal (ensure you have run the `export` commands above) and start training:

   ```
   python dreamer.py \
       --configs carla \
       --logdir ./logdir/carla \
       --seed 0
   ```


  

  ### 4. Atari 100k



To train on Atari games (e.g., Alien) with 100k interaction steps.

**Prerequisites:**

- **Install ROMs:** `atari-py` requires ROM files to be imported. Please run the following commands to download and import them (ensure you have `wget` and `unrar` installed):


  ``` bash
  mkdir roms && cd roms
  wget -L -nv http://www.atarimania.com/roms/Roms.rar
  unrar x -o+ Roms.rar
  python -m atari_py.import_roms ROMS
  cd .. && rm -rf roms
  ```

**Run Training:**


``` bash
python dreamer.py \
    --configs atari100k \
    --task atari_alien \
    --logdir ./logdir/atari \
    --seed 0
```


## 📌 Citation



If you find this code or paper useful for your research, please cite our paper:


```
@inproceedings{zhang2025leveraging,
  title={Leveraging Conditional Dependence for Efficient World Model Denoising},
  author={Zhang, Shaowei and Cao, Jiahan and Cheng, Dian and Zhou, Xunlan and Wan, Shenghua and Gan, Le and Zhan, De-Chuan},
  booktitle={Advances in Neural Information Processing Systems},
  year={2025}
}
```

  

 ## 🎉 Acknowledgments

We sincerely appreciate the following github repos for their valuable contribution:

- DreamerV3-torch: [https://github.com/NM512/dreamerv3-torch](https://github.com/NM512/dreamerv3-torch)
- TIA: [https://github.com/kyonofx/tia](https://github.com/kyonofx/tia)
- Iso-Dream: [https://github.com/panmt/Iso-Dream](https://github.com/panmt/Iso-Dream)
- DBC: [https://github.com/facebookresearch/deep_bisim4control](https://github.com/facebookresearch/deep_bisim4control)
- Distracting Control Suite
: [https://github.com/google-research/google-research/tree/master/distracting_control](https://github.com/google-research/google-research/tree/master/distracting_control)


## 📜 License

Code licensed under the MIT License.