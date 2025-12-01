# Modified from TIA.

import numpy as np
import gym
import os

# from dm_control import suite
import local_dm_control_suite as suite

import cv2
import skvideo.io
import random
import tqdm
import glob


def _flatten_obs(obs):
    obs_pieces = []
    for v in obs.values():
        flat = np.array([v]) if np.isscalar(v) else v.ravel()
        obs_pieces.append(flat)
    return np.concatenate(obs_pieces, axis=0)


class ImageSource(object):
    """
    Source of natural images to be added to a simulated environment.
    """

    def get_image(self):
        """
        Returns:
            an RGB image of [h, w, 3] with a fixed shape.
        """
        pass

    def reset(self):
        """ Called when an episode ends. """
        pass


class RandomColorSource(ImageSource):

    def __init__(self, shape):
        """
        Args:
            shape: [h, w]
        """
        self.shape = shape
        self.arr = None
        self.reset()

    def reset(self):
        self._color = np.random.randint(0, 256, size=(3, ))
        self.arr = np.zeros((self.shape[0], self.shape[1], 3))
        self.arr[:, :] = self._color

    def get_image(self):
        return self.arr


class NoiseSource(ImageSource):

    def __init__(self, shape, strength=255):
        """
        Args:
            shape: [h, w]
            strength (int): the strength of noise, in range [0, 255]
        """
        self.shape = shape
        self.strength = strength

    def get_image(self):
        return np.random.randn(self.shape[0], self.shape[1], 3) * self.strength


class RandomImageSource(ImageSource):

    def __init__(self, shape, filelist, total_frames=None, grayscale=False):
        """
        Args:
            shape: [h, w]
            filelist: a list of image files
        """
        self.grayscale = grayscale
        self.total_frames = total_frames
        self.shape = shape
        self.filelist = filelist
        self.build_arr()
        self.current_idx = 0
        self.reset()

    def build_arr(self):
        self.total_frames = self.total_frames if self.total_frames else len(
            self.filelist)
        self.arr = np.zeros((self.total_frames, self.shape[0], self.shape[1]) +
                            ((3, ) if not self.grayscale else (1, )))
        for i in range(self.total_frames):
            fname = self.filelist[i % len(self.filelist)]
            if self.grayscale:
                im = cv2.imread(fname, cv2.IMREAD_GRAYSCALE)[..., None]
            else:
                im = cv2.imread(fname, cv2.IMREAD_COLOR)
            self.arr[i] = cv2.resize(im, (
                self.shape[1],
                self.shape[0]))  ## THIS IS NOT A BUG! cv2 uses (width, height)

    def reset(self):
        self._loc = np.random.randint(0, self.total_frames)

    def get_image(self):
        return self.arr[self._loc]


class RandomVideoSource(ImageSource):

    def __init__(self, shape, filelist, total_frames=None, grayscale=False):
        """
        Args:
            shape: [h, w]
            filelist: a list of video files
        """
        self.grayscale = grayscale
        self.total_frames = total_frames
        self.shape = shape
        self.filelist = filelist
        self.build_arr()
        self.current_idx = 0
        self.reset()

    def build_arr(self):
        if not self.total_frames:
            self.total_frames = 0
            self.arr = None
            random.shuffle(self.filelist)
            for fname in tqdm.tqdm(self.filelist,
                                   desc="Loading videos for natural",
                                   position=0):
                if self.grayscale:
                    frames = skvideo.io.vread(fname,
                                              outputdict={"-pix_fmt": "gray"})
                else:
                    frames = skvideo.io.vread(fname)
                local_arr = np.zeros((frames.shape[0], self.shape[0],
                                      self.shape[1]) +
                                     ((3, ) if not self.grayscale else (1, )))
                for i in tqdm.tqdm(range(frames.shape[0]),
                                   desc="video frames",
                                   position=1):
                    local_arr[i] = cv2.resize(
                        frames[i],
                        (self.shape[1], self.shape[0]
                         ))  ## THIS IS NOT A BUG! cv2 uses (width, height)
                if self.arr is None:
                    self.arr = local_arr
                else:
                    self.arr = np.concatenate([self.arr, local_arr], 0)
                self.total_frames += local_arr.shape[0]
        else:
            self.arr = np.zeros((self.total_frames, self.shape[0],
                                 self.shape[1]) +
                                ((3, ) if not self.grayscale else (1, )))
            total_frame_i = 0
            file_i = 0
            with tqdm.tqdm(total=self.total_frames,
                           desc="Loading videos for natural") as pbar:
                while total_frame_i < self.total_frames:
                    if file_i % len(self.filelist) == 0:
                        random.shuffle(self.filelist)
                    file_i += 1
                    fname = self.filelist[file_i % len(self.filelist)]
                    if self.grayscale:
                        frames = skvideo.io.vread(
                            fname, outputdict={"-pix_fmt": "gray"})
                    else:
                        frames = skvideo.io.vread(fname)
                    for frame_i in range(frames.shape[0]):
                        if total_frame_i >= self.total_frames: break
                        if self.grayscale:
                            self.arr[total_frame_i] = cv2.resize(
                                frames[frame_i], (self.shape[1], self.shape[0])
                            )[...,
                              None]  ## THIS IS NOT A BUG! cv2 uses (width, height)
                        else:
                            self.arr[total_frame_i] = cv2.resize(
                                frames[frame_i],
                                (self.shape[1], self.shape[0]))
                        pbar.update(1)
                        total_frame_i += 1

    def reset(self):
        self._loc = np.random.randint(0, self.total_frames)

    def get_image(self):
        img = self.arr[self._loc % self.total_frames]
        self._loc += 1
        return img


# class DMCWrapper:
class DMCTIADrivingWrapper:
    metadata = {}

    def __init__(
        self,
        name,
        video_dir,
        action_repeat=1,
        size=(64, 64),
        camera=None,
        seed=0,
        total_frames=1000,
        img_source='video',
    ):
        resource_files = os.path.join(video_dir, '*.mp4')
        domain, task = name.split("_", 1)
        if domain == "cup":  # Only domain with multiple words.
            domain = "ball_in_cup"
        if isinstance(domain, str):

            self._env = suite.load(
                domain,
                task,
                task_kwargs={"random": seed},
            )
        else:
            assert task is None
            self._env = domain()

        self._action_repeat = action_repeat
        self._size = size
        if camera is None:
            camera = dict(quadruped=2).get(domain, 0)
        self._camera = camera
        self.reward_range = [-np.inf, np.inf]

        # for driving car background
        self._img_source = img_source
        self._resource_files = resource_files

        # background
        if img_source is not None:
            shape2d = size
            if img_source == "color":
                self._bg_source = RandomColorSource(shape2d)
            elif img_source == "noise":
                self._bg_source = NoiseSource(shape2d)
            else:
                files = glob.glob(os.path.expanduser(resource_files))
                assert len(
                    files), "Pattern {} does not match any files".format(
                        resource_files)
                if img_source == "images":
                    self._bg_source = RandomImageSource(
                        shape2d,
                        files,
                        grayscale=True,
                        total_frames=total_frames)
                elif img_source == "video":
                    self._bg_source = RandomVideoSource(
                        shape2d,
                        files,
                        grayscale=True,
                        total_frames=total_frames)
                else:
                    raise Exception("img_source %s not defined." % img_source)

    def _get_obs(self, time_step):
        obs = self.render()
        if self._img_source is not None:
            mask = np.logical_and(
                (obs[:, :, 2] > obs[:, :, 1]),
                (obs[:, :, 2] > obs[:, :, 0]))  # hardcoded for dmc
            bg = self._bg_source.get_image()
            obs[mask] = bg[mask]

        obs = obs.copy()
        return obs

    @property
    def observation_space(self):
        spaces = {}
        for key, value in self._env.observation_spec().items():
            if len(value.shape) == 0:
                shape = (1, )
            else:
                shape = value.shape
            spaces[key] = gym.spaces.Box(-np.inf,
                                         np.inf,
                                         shape,
                                         dtype=np.float32)
        spaces["image"] = gym.spaces.Box(0,
                                         255,
                                         self._size + (3, ),
                                         dtype=np.uint8)
        return gym.spaces.Dict(spaces)

    @property
    def action_space(self):
        spec = self._env.action_spec()
        return gym.spaces.Box(spec.minimum, spec.maximum, dtype=np.float32)

    def step(self, action):

        assert np.isfinite(action).all(), action
        reward = 0

        for _ in range(self._action_repeat):
            time_step = self._env.step(action)
            reward += time_step.reward or 0
            done = time_step.last()
            if done:
                break

        obs = dict(time_step.observation)
        obs = {
            key: [val] if len(val.shape) == 0 else val
            for key, val in obs.items()
        }
        obs["image"] = self._get_obs(time_step)
        obs["is_terminal"] = False if time_step.first(
        ) else time_step.discount == 0
        obs["is_first"] = time_step.first()
        done = time_step.last()
        info = {"discount": np.array(time_step.discount, np.float32)}
        return obs, reward, done, info

    def reset(self):
        time_step = self._env.reset()
        obs = dict(time_step.observation)
        obs = {
            key: [val] if len(val.shape) == 0 else val
            for key, val in obs.items()
        }
        obs["image"] = self._get_obs(time_step)
        obs["is_terminal"] = False if time_step.first(
        ) else time_step.discount == 0
        obs["is_first"] = time_step.first()
        return obs

    def render(self, *args, **kwargs):
        if kwargs.get("mode", "rgb_array") != "rgb_array":
            raise ValueError("Only render mode 'rgb_array' is supported.")
        return self._env.physics.render(*self._size, camera_id=self._camera)
