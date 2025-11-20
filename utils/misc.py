import pandas as pd
import numpy as np
import jax.numpy as jnp


def read_camera_sensitivity(x, dtype=jnp.float32, csv_path='./examples/notebook/sony_imx174.csv'):
    df = pd.read_csv(csv_path, skiprows=1)
    xp = df['X'].values 
    r_response = df['Y']
    g_response = df['Y.1']
    b_response = df['Y.2']
    
    r_response = jnp.array(r_response, dtype=dtype)
    g_response = jnp.array(g_response, dtype=dtype)
    b_response = jnp.array(b_response, dtype=dtype)
    xp = jnp.array(xp, dtype=dtype) * 1e-9

    r_sensitivity = jnp.interp(x, xp, r_response)
    g_sensitivity = jnp.interp(x, xp, g_response)
    b_sensitivity = jnp.interp(x, xp, b_response)
    g_sum = g_sensitivity.sum()
    
    return jnp.stack([r_sensitivity, g_sensitivity, b_sensitivity], axis=0) / g_sum


def read_laser_profile(csv_path='datasets/Spectrum/Illuminant/laser_pl201_spectrum.csv', dtype=jnp.float32):
    df = pd.read_csv(csv_path, header=None, names=["x", "y"])
    x = np.array(df['x'], dtype=dtype) * 1e-9
    y = np.clip(np.array(df['y'], dtype=dtype), 0, 1)
    y = y / y.max()
    return x, y


if __name__ == '__main__':
    import jax
    import jax.numpy as jnp
    import numpy as np
    import matplotlib.pyplot as plt
    from scalax.utils import JaxRNG
    from scipy.interpolate import interp1d
    x, y = read_laser_profile()
    
    threadhold = 0.1
    JaxRNG.init_global_rng(55)
    key = JaxRNG.next_rng()
    
    # jax.random.normal(key, shape=(3,)) * 
    x_thr = x[y > threadhold]
    y_thr = y[y > threadhold]
    print(x_thr.shape)
    wvl_step = x_thr[1:] - x_thr[:-1]
    print(wvl_step.min())
    
    sample_size = (3, )
    interpolator = interp1d(x_thr, y_thr, kind='nearest', fill_value='extrapolate')
    x_sampled = jax.random.choice(key, interpolator.x, shape=sample_size, replace=False, p=interpolator.y) #+ jax.random.normal(key, shape=sample_size) * wvl_step.min()
    
    y_sampled = interpolator(x_sampled) * (1 + jax.random.normal(key+2, shape=sample_size) * 0.03)
    # y_sampled = y_sampled * variations
    
    plt.plot(x, y)
    plt.plot(x_thr, y_thr, 'o')
    plt.vlines(x_thr, ymin=0, ymax=y_thr, color='blue', linestyle='-', linewidth=2)
    plt.scatter(x_thr, y_thr, color='red', zorder=3)
    # plt.plot(x_sampled, y_sampled, 'x')
    
    plt.show()
