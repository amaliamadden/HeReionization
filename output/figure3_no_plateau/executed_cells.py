# Cell 8
from analysis.history_region import plot_ionization_history


def plot_F_factor(C_pairs, C_values, x_HeIII_history_func, colors, output_folder):
    """Plot F(z) factor vs redshift."""
    fig, ax = setup_plot(
        xlabel=r'$z$', ylabel=r'$F(z)$',
        xscale='linear', yscale='linear',
        xlim=(2, 6), ylim=(0.3, 1), filename='fz.pdf'
    )
    redshift_axis_signature(
        C_pairs, C_pairs[0, :, 1], axis=1, convention='earliest_first', name='C/z query pairs'
    )
    for i in range(len(C_values)):
        z_curve = C_pairs[i, :, 1]
        points = x_HeIII_history_func(C_pairs[i])
        redshift_axis_signature(points, z_curve, convention='earliest_first', name=f'HeIII history C={C_values[i]}')
        F = overlap_factor(np.clip(points, 0, 1))
        redshift_axis_signature(F, z_curve, convention='earliest_first', name=f'F history C={C_values[i]}')
        ax.plot(z_curve, F, label=fr'$\bar C={C_values[i]}$', color=colors[i])
    finalize_plot(output_folder, 'fz.pdf', legend_loc='lower right')


# Cell 9
C_values = [0, 1, 2, 3, 4, 5]
z_vals = np.linspace(6, 2, 100)
ionization_z_signature = redshift_axis_signature(
    z_vals, z_vals, convention='earliest_first', name='ionization redshifts'
)
ionization_history_signature = redshift_axis_signature(
    x_HeIII_solutions, z_vals, axis=1, convention='earliest_first', name='x_HeIII_solutions'
)

history_region = plot_ionization_history(z_vals, xgfs, output_folder)
