"""Plotting helpers for visualization with Matplotlib and Plotly.
Includes colorbar imshow, grid cropping/scaling, and synchronized zoom.
"""
import matplotlib.pyplot as plt
import plotly.subplots as sp
import plotly.graph_objects as go
from PIL import Image
from mpl_toolkits.axes_grid1 import make_axes_locatable


def ax_settings(ax, hide_axis=True):
    """Apply common axis settings: grid, hidden spines, and optional axis hiding."""
    ax.grid(True)
    ax.grid(color='gray', linestyle='--', linewidth=0.5)
        
    ax.spines['top'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # # To disable x-axis and y-axis
    if hide_axis:
        ax.xaxis.set_visible(False)
        ax.yaxis.set_visible(False)

    
def imshow_with_colorbar(fig, ax, data, hide_axis=True, **kwargs):
    """Show 2D data with side colorbar on given axis.

    Args:
        fig (matplotlib.figure.Figure): figure.
        ax (matplotlib.axes.Axes): axes.
        data (np.ndarray): 2D array.
        hide_axis (bool): hide axis.
        **kwargs: passed to `imshow`.
    """
    im = ax.imshow(data, **kwargs)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='5%', pad=0.05)
    fig.colorbar(im, cax=cax, orientation='vertical')
    ax_settings(ax, hide_axis=hide_axis)
    # return cax


def crop_center(img, shape):
    """Center-crop array to `(cropy, cropx)`; returns original if smaller."""
    cropy, cropx = shape
    y, x = img.shape[-2:]
    
    # Check if the given shape is larger than the image shape
    if cropy > y or cropx > x:
        # Return the original image if the crop shape is larger
        return img
    
    startx = x // 2 - (cropx // 2)
    starty = y // 2 - (cropy // 2)
    return img[..., starty:starty + cropy, startx:startx + cropx]


def PIL_scale_short_side(img, target_size):
    """Scale the short side of a PIL image to `target_size`, preserving aspect ratio.

    Args:
        img (PIL.Image.Image): image.
        target_size (int): target short side.

    Returns:
        PIL.Image.Image: resized image.
    """
    # Get original dimensions
    original_width, original_height = img.size

    # Determine the short side and scaling factor
    short_side = min(original_width, original_height)
    scale_factor = target_size / short_side

    # Calculate new dimensions
    new_width = int(original_width * scale_factor)
    new_height = int(original_height * scale_factor)

    # Resize the image
    resized_img = img.resize((new_width, new_height), Image.Resampling.BICUBIC)
    return resized_img


def PIL_center_crop(image, target_width, target_height):
    """Center-crop PIL image to `(target_width, target_height)`.

    Args:
        image (PIL.Image.Image): image.
        target_width (int): width.
        target_height (int): height.

    Returns:
        PIL.Image.Image: cropped image.
    """
    # Get original dimensions
    original_width, original_height = image.size

    # Calculate the coordinates for the cropping box
    left = (original_width - target_width) / 2
    top = (original_height - target_height) / 2
    right = (original_width + target_width) / 2
    bottom = (original_height + target_height) / 2

    # Crop the image
    cropped_image = image.crop((left, top, right, bottom))
    return cropped_image


is_updating = False  # Global variable to track if the figure is being updated
def plot_multi_channel_tensor(data, rows, main_title=None, sub_titles=None, vmin=None, vmax=None, save_file_name=None, use_plotly=False, cmap=None, colorbar=False):
    """Plot 2D slices from a 3D tensor as a grid using Matplotlib or Plotly.

    Args:
        data (np.ndarray): tensor of shape `(A, B, C)`.
        rows (int): number of rows.
        main_title (Optional[str]): figure title.
        sub_titles (Optional[List[str]]): per-subplot titles.
        vmin, vmax (Optional[float]): value limits.
        save_file_name (Optional[str]): file path to save.
        use_plotly (bool): use Plotly instead of Matplotlib.
        cmap (Optional[str]): colormap.
        colorbar (bool): show colorbar.

    Returns:
        Figure: Matplotlib or Plotly figure.
    """
    A, B, C = data.shape

    # Calculate the number of rows and columns for the subplot grid
    cols = (A // rows) + min(1, A % rows)

    if use_plotly:
        # Create a subplot grid
        fig = sp.make_subplots(rows=rows, cols=cols, subplot_titles=[f"Image {i + 1}" if sub_titles is None else sub_titles[i] for i in range(A)])

        # Plot each image in a subplot
        for i in range(A):
            row = i // cols + 1
            col = i % cols + 1
            fig.add_trace(
                go.Heatmap(
                    z=data[i, :, :],
                    colorscale='Viridis',
                    zmin=vmin,
                    zmax=vmax,
                    showscale=False
                ),
                row=row,
                col=col
            )

        # Update layout to adjust titles and layout
        fig.update_layout(
            height=rows * 350,  # Adjust height based on the number of rows
            width=cols * 300,   # Adjust width based on the number of columns
            title_text=main_title,
        )

        # Save the plot if a file name is provided
        if save_file_name is not None:
            fig.write_image(save_file_name)
            
        fig.show()
    else:
        # Create a subplot grid
        fig, axs = plt.subplots(rows, cols, figsize=(cols * 3, rows * 4))
        if main_title:
            fig.suptitle(main_title, y=1.05, fontsize=24)  # Increased y position for main title

        # Plot each image in a subplot
        for i in range(A):
            row = i // cols
            col = i % cols
            ax = axs[row, col] if rows > 1 else axs[col]
            im = ax.imshow(data[i, :, :], cmap=cmap, vmin=vmin, vmax=vmax)
            if colorbar:
                plt.colorbar(im, ax=ax)
            if sub_titles is None:
                ax.set_title(f"Image {i + 1}", pad=0)  # Added padding between title and image
            else:
                ax.set_title(sub_titles[i], pad=0)  # Added padding between title and image
            ax.axis('off')

        # Add more spacing between rows
        # plt.subplots_adjust(hspace=0.4)  # Increased vertical space between subplots        
        # plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjusted rect parameter to leave more space at top
        
        if save_file_name is not None:
            plt.savefig(save_file_name, bbox_inches='tight')
        else:
            # Synchronize zoom functionality
            def on_xlim_ylim_changed(event_ax):
                global is_updating
                if is_updating:
                    return

                try:
                    # Enable flag to prevent recursive callbacks
                    is_updating = True
                    
                    # Get xlim and ylim of the main axis
                    xlim = event_ax.get_xlim()
                    ylim = event_ax.get_ylim()
                    
                    # Update xlim and ylim for all other subplots
                    for ax in axs.flatten():
                        if ax != event_ax:
                            ax.set_xlim(xlim)
                            ax.set_ylim(ylim)
                    
                    # Refresh the figure
                    fig.canvas.draw_idle()
                
                finally:
                    # Disable the flag
                    is_updating = False

            # Add callback functions for each axis
            for ax in axs.flatten():
                ax.callbacks.connect('xlim_changed', lambda ax: on_xlim_ylim_changed(ax))
                ax.callbacks.connect('ylim_changed', lambda ax: on_xlim_ylim_changed(ax))            

    return fig


def visualize_phase_profile(phase_nominal):
    """Create a Plotly heatmap for a phase profile.

    Args:
        phase_nominal (np.ndarray): 2D phase.

    Returns:
        plotly.graph_objects.Figure: heatmap figure.
    """
    fig_phase = go.Figure()
    fig_phase.add_trace(
        go.Heatmap(
            z=phase_nominal,
            colorscale='Viridis',
            showscale=False
        ),
    )
    fig_phase.update_layout(height=500, width=500, title_text="Nominal Phase Profile")
    # fig_phase.show()
    return fig_phase


def inspect_line_profile(xs, line_profile, title, labels, xaxis_title='Pixel Index', yaxis_title='Intensity'):
    """Plot multiple line profiles using Plotly.

    Args:
        xs (np.ndarray): x-axis values.
        line_profile (np.ndarray): 2D array with lines to plot.
        title (str): figure title.
        labels (List[str]): line labels.
        xaxis_title (str): x-axis title.
        yaxis_title (str): y-axis title.

    Returns:
        plotly.graph_objects.Figure: line plot figure.
    """
    # Plot line profiles using Plotly
    fig_profiles = go.Figure()
    
    for i in range(line_profile.shape[0]):
        fig_profiles.add_trace(
            go.Scatter(
                x=xs,
                y=line_profile[i],
                mode='lines',
                name=str(labels[i]) if labels is not None else None
            )
        )
    
    fig_profiles.update_layout(
        height=600,
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
    )
    
    # fig_profiles.show()
    return fig_profiles


if __name__ == '__main__':
    import numpy as np
    # 6720 x 4480 Canon EOS 5D5
    
    # 4000 x 6000 
    #  4000 * 5.36e-6 / 1e-6 = 21440.0
    
    img = 'datasets/pexels_selected/pexels-ruiyang-zhang-915467-3204950.jpg'    
    img = Image.open(img).convert('L')

    print(img.size)
    img = PIL_scale_short_side(img, 4010)
    print(img.size)
    img = PIL_center_crop(img, 4000, 6000)
    print(img.size)
    
    imgpath = f'datasets/pexels_selected/pexels-ruiyang-zhang-915467-3204950_{img.size}.png'
    
    img.save(imgpath)
    
    # plt.imshow(np.array(img), cmap='gray')
    # plt.show()
    # pass