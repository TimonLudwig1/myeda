# example call

# plot_grid(
#     fig_a,                                 # figure → pasted in as an image
#     fig_b,
#     (plot_t_cdf, {"df": 5}),               # function + kwargs → drawn into the slot
#     (plot_normal_pdf, {"mu": 0, "sigma": 2}),
#     plot_some_hist,                        # bare function, no args needed
#     ncols=2,
# )

import math
import numpy as np
import matplotlib.pyplot as plt

def _fig_to_array(fig):
    fig.canvas.draw()                              # render the figure
    return np.asarray(fig.canvas.buffer_rgba())    # shape (height, width, 4)

# # inside plot_grid, for an item that is a Figure:
# img = _fig_to_array(item)
# ax.imshow(img)
# ax.axis("off")        # hide the ticks/frame of the slot, the image has its own

def plot_grid(*items, ncols: int | None = None, nrows: int | None = None, figsize=None):
    # check each inputs type
    # Figure paste as an image in the grid
    # function gets drawn
    # if no ncols and nrows, grid will be constructed automatically
    # *items collects all extra positional arguments into a tuple - can use len
    n = len(items)
    if nrows is not None and ncols is not None:
        fig, axes = plt.subplots(nrows, ncols)
    elif ncols is not None and nrows is None: # only ncols given
        # ceiling value, so smallest grid that is still large enough
        nrows = math.ceil(n/ncols)
        fig, axes = plt.subplots(nrows, ncols, squeeze=False) # always give 2D array for axes back
        axes = axes.flatten()  # flatten 2D array to 1D
    elif nrows is not None and ncols is None: # only nrows given
        ncols = math.ceil(n/nrows)
        fig, axes = plt.subplots(nrows, ncols, squeeze=False)
        axes = axes.flatten() 
    else:
        sqrtn = np.sqrt(n)
        # find the smalles possible grid, with symmetrical -> add 1 col -> fill up, add row so symmetrical -> … 
        if not sqrtn.is_integer():
            # search closest smaller square number 
            # add + 1 to cols (because it would be sqrt n * sqrt n grid)
            # exanmple: 5 -> 2 x 2+1 grid 
            for i in range(n, -1, -1):
                if np.sqrt(i).is_integer():
                    nrows = int(np.sqrt(i))
                    ncols = int(np.sqrt(i)) + 1
                    break
        else: 
            nrows, ncols = int(sqrtn), int(sqrtn)

        assert nrows is not None and ncols is not None
        fig, axes = plt.subplots(nrows, ncols, squeeze=False)
        axes = axes.flatten()

    # now, grid is prepared - use zip() to give each axes an item - but only after everything is prepared to draw or paste
    grid_objects = zip(axes, items)




# fig, (ax1, ax2) = plt.subplots(1, 2)
# fig.suptitle('Horizontally stacked subplots')
# ax1.plot(x, y)
# ax2.plot(x, -y)
