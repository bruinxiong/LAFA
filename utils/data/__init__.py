import numpy as np
import jax
import jax.numpy as jnp
import random
from jax_dataloader import Dataset
from functools import partial


class ArrayDictDataset(Dataset):
    def __init__(
        self, 
        array_dict,
        rand_aug: bool = False,
        **kwargs,
    ):
        self.keys = list(array_dict.keys())
        for key in array_dict.keys():
            assert array_dict[key].shape[0] == array_dict[self.keys[0]].shape[0]
        self.array_dict = array_dict
        self.rand_aug = rand_aug
        self.kwargs = kwargs

    def __len__(self):
        return self.array_dict[self.keys[0]].shape[0]

    def __getitem__(self, index):
        B = index.shape[0]
        if self.rand_aug:
            # mode = random.randint(0, 7)
            # data = jax.tree_util.tree_map(lambda x: rand_data_aug(x[index], mode=mode), self.array_dict)
            modes = np.random.randint(0, 8, size=(B,))
            data = jax.tree_util.tree_map(lambda x: jnp.stack([rand_data_aug(x[index[i]], mode=modes[i], **self.kwargs) for i in range(B)], axis=0), self.array_dict)
        else:
            data = jax.tree_util.tree_map(lambda x: x[index], self.array_dict)
        return data


def rand_data_aug(data, axes=(-3, -2), mode=None):
    # flipud = lambda x: x[::-1, :, :]
    flipud = partial(jnp.flip, axis=axes[0])

    if mode is None:
        mode = random.randint(0, 7)
    if mode == 0:
        # original
        data = data
    elif mode == 1:
        # flip up and down
        data = flipud(data)
    elif mode == 2:
        # rotate counterwise 90 degree
        data = jnp.rot90(data, axes=axes)
    elif mode == 3:
        # rotate 90 degree and flip up and down
        data = jnp.rot90(data, axes=axes)
        data = flipud(data)
    elif mode == 4:
        # rotate 180 degree
        data = jnp.rot90(data, k=2, axes=axes)
    elif mode == 5:
        # rotate 180 degree and flip
        data = jnp.rot90(data, k=2, axes=axes)
        data = flipud(data)
    elif mode == 6:
        # rotate 270 degree
        data = jnp.rot90(data, k=3, axes=axes)
    elif mode == 7:
        # rotate 270 degree and flip
        data = jnp.rot90(data, k=3, axes=axes)
        data = flipud(data)

    return data
