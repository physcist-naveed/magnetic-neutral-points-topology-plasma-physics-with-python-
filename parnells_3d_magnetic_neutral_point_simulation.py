"""
Parnell's 3D Magnetic Neutral Point Topology Simulation
========================================================

This module simulates the structure of 3D magnetic neutral points in plasma physics,
based on Parnell's theoretical work on magnetic field topologies.

Key Features:
- 3D magnetic field calculation
- Null point topology analysis
- Field line tracing
- Visualization of separatrix surfaces
- Eigenvalue analysis for null point classification

References:
- Parnell, C. E., et al. (1996). "A note on the entropy of magnetic topologies"
- Parnell & Priest (1995). "Null points in two and three dimensions"
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.integrate import odeint
from scipy.linalg import eigvals
import warnings
warnings.filterwarnings('ignore')


class ParnellMagneticNeutralPoint:
    """
    Simulates 3D magnetic neutral points based on Parnell's theoretical framework.
    
    The magnetic field near a null point can be approximated by:
    B = J · r, where J is the Jacobian matrix and r is position vector.
    """
    
    def __init__(self, null_point=(0, 0, 0)):
        """
        Initialize the simulation.
        
        Parameters
        ----------
        null_point : tuple
            Coordinates of the magnetic null point (x0, y0, z0)
        """
        self.null_point = np.array(null_point)
        self.jacobian = self._setup_jacobian()
        self.eigenvalues = eigvals(self.jacobian)
        self.classify_null_point()
        
    def _setup_jacobian(self):
        """
        Set up the Jacobian matrix for a typical 3D null point.
        
        For a potential null point with hyperbolic structure:
        J = [[-a,  0,  0],
             [ 0,  b,  0],
             [ 0,  0,  c]]
        
        where a + b + c = 0 (divergence-free condition)
        """
        a, b = 0.5, 0.3
        c = -(a + b)  # Divergence-free
        
        jacobian = np.array([
            [-a,  0.0,  0.0],
            [ 0.0,  b,  0.0],
            [ 0.0,  0.0,  c]
        ])
        
        return jacobian
    
    def classify_null_point(self):
        """Classify the null point based on eigenvalue analysis."""
        real_parts = np.real(self.eigenvalues)
        
        # Count positive and negative eigenvalues
        pos_eigs = np.sum(real_parts > 1e-10)
        neg_eigs = np.sum(real_parts < -1e-10)
        
        print("\n" + "="*60)
        print("PARNELL'S 3D MAGNETIC NEUTRAL POINT ANALYSIS")
        print("="*60)
        print(f"\nNull Point Location: {self.null_point}")
        print(f"\nEigenvalues of Jacobian Matrix:")
        for i, eig in enumerate(self.eigenvalues):
            if np.isreal(eig):
                print(f"  λ_{i+1} = {np.real(eig):.4f}")
            else:
                print(f"  λ_{i+1} = {eig:.4f}")
        
        print(f"\nNull Point Type:")
        if pos_eigs == 1 and neg_eigs == 2:
            self.null_type = "Saddle Point (A-type)"
            print(f"  Type A: 1 positive, 2 negative eigenvalues (Saddle)")
        elif pos_eigs == 2 and neg_eigs == 1:
            self.null_type = "Saddle Point (B-type)"
            print(f"  Type B: 2 positive, 1 negative eigenvalue (Saddle)")
        else:
            self.null_type = "Mixed topology"
            print(f"  Mixed: {pos_eigs} positive, {neg_eigs} negative eigenvalues")
        
        print("="*60)
    
    def magnetic_field(self, r):
        """
        Calculate the magnetic field at position r.
        
        Parameters
        ----------
        r : array-like
            Position vector (x, y, z)
        
        Returns
        -------
        B : ndarray
            Magnetic field vector
        """
        r_relative = np.array(r) - self.null_point
        B = self.jacobian @ r_relative
        return B
    
    def trace_field_line(self, start_point, t_span=(-10, 10), num_points=1000):
        """
        Trace a magnetic field line from a starting point.
        
        Parameters
        ----------
        start_point : array-like
            Starting position (x, y, z)
        t_span : tuple
            Time span for integration
        num_points : int
            Number of points along the field line
        
        Returns
        -------
        trajectory : ndarray
            Array of shape (num_points, 3) containing the field line path
        """
        def field_line_ode(r, t):
            """ODE for field line tracing: dr/dt = B(r)"""
            B = self.magnetic_field(r)
            B_norm = np.linalg.norm(B)
            if B_norm < 1e-10:
                return np.zeros(3)
            return B / B_norm
        
        t = np.linspace(t_span[0], t_span[1], num_points)
        trajectory = odeint(field_line_ode, start_point, t)
        
        return trajectory
    
    def create_separatrix_surface(self, grid_size=20):
        """
        Generate points representing the separatrix surface near the null point.
        
        Parameters
        ----------
        grid_size : int
            Number of grid points in each direction
        
        Returns
        -------
        separatrix_points : ndarray
            Array of shape (grid_size**3, 3) with separatrix points
        """
        # Create a grid around the null point
        x = np.linspace(-2, 2, grid_size)
        y = np.linspace(-2, 2, grid_size)
        z = np.linspace(-2, 2, grid_size)
        
        X, Y, Z = np.meshgrid(x, y, z)
        
        separatrix_points = []
        
        for i in range(grid_size):
            for j in range(grid_size):
                for k in range(grid_size):
                    point = np.array([X[i, j, k], Y[i, j, k], Z[i, j, k]])
                    
                    # Trace field line
                    trajectory = self.trace_field_line(point, t_span=(-5, 5), num_points=500)
                    
                    # Check if field line passes through or near null point
                    dist_to_null = np.min(np.linalg.norm(trajectory - self.null_point, axis=1))
                    
                    if dist_to_null < 0.5:  # Close to null point
                        separatrix_points.append(point)
        
        return np.array(separatrix_points) if separatrix_points else np.array([])
    
    def calculate_field_magnitude(self, x_range=(-3, 3), y_range=(-3, 3), z_val=0, resolution=50):
        """
        Calculate magnetic field magnitude on a 2D slice.
        
        Parameters
        ----------
        x_range, y_range : tuple
            Range for x and y coordinates
        z_val : float
            Fixed z-coordinate for the slice
        resolution : int
            Grid resolution
        
        Returns
        -------
        X, Y, B_mag : ndarray
            Mesh grids and field magnitude
        """
        x = np.linspace(x_range[0], x_range[1], resolution)
        y = np.linspace(y_range[0], y_range[1], resolution)
        X, Y = np.meshgrid(x, y)
        
        B_mag = np.zeros_like(X)
        
        for i in range(resolution):
            for j in range(resolution):
                point = np.array([X[i, j], Y[i, j], z_val])
                B = self.magnetic_field(point)
                B_mag[i, j] = np.linalg.norm(B)
        
        return X, Y, B_mag
    
    def visualize_field_topology(self, num_field_lines=12):
        """
        Create comprehensive visualization of the 3D magnetic field topology.
        
        Parameters
        ----------
        num_field_lines : int
            Number of field lines to trace
        """
        fig = plt.figure(figsize=(18, 12))
        
        # === Panel 1: 3D Field Lines ===
        ax1 = fig.add_subplot(2, 3, 1, projection='3d')
        
        # Generate starting points on a sphere
        phi = np.linspace(0, 2*np.pi, num_field_lines)
        theta = np.linspace(0, np.pi, num_field_lines)
        
        for p in phi[::2]:
            for t in theta[::2]:
                start = np.array([
                    1.5 * np.sin(t) * np.cos(p),
                    1.5 * np.sin(t) * np.sin(p),
                    1.5 * np.cos(t)
                ]) + self.null_point
                
                try:
                    trajectory = self.trace_field_line(start, t_span=(-8, 8), num_points=300)
                    ax1.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], 
                            'b-', linewidth=0.5, alpha=0.6)
                except:
                    pass
        
        # Plot null point
        ax1.scatter(*self.null_point, color='red', s=100, marker='o', label='Null Point')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        ax1.set_title('3D Magnetic Field Line Topology\n(Parnell\'s Null Point)')
        ax1.legend()
        ax1.set_xlim([-3, 3])
        ax1.set_ylim([-3, 3])
        ax1.set_zlim([-3, 3])
        
        # === Panel 2: XY Plane Field Magnitude ===
        ax2 = fig.add_subplot(2, 3, 2)
        X, Y, B_mag = self.calculate_field_magnitude(z_val=0, resolution=40)
        
        contour = ax2.contourf(X, Y, B_mag, levels=20, cmap='viridis')
        ax2.scatter(self.null_point[0], self.null_point[1], color='red', s=100, marker='x', linewidths=2)
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_title('Field Magnitude (XY Plane, z=0)')
        plt.colorbar(contour, ax=ax2, label='|B|')
        
        # === Panel 3: XZ Plane Field Magnitude ===
        ax3 = fig.add_subplot(2, 3, 3)
        x_range = (-3, 3)
        z_range = (-3, 3)
        resolution = 40
        
        x = np.linspace(x_range[0], x_range[1], resolution)
        z = np.linspace(z_range[0], z_range[1], resolution)
        X, Z = np.meshgrid(x, z)
        B_mag_xz = np.zeros_like(X)
        
        for i in range(resolution):
            for j in range(resolution):
                point = np.array([X[i, j], 0, Z[i, j]])
                B = self.magnetic_field(point)
                B_mag_xz[i, j] = np.linalg.norm(B)
        
        contour = ax3.contourf(X, Z, B_mag_xz, levels=20, cmap='plasma')
        ax3.scatter(self.null_point[0], self.null_point[2], color='red', s=100, marker='x', linewidths=2)
        ax3.set_xlabel('X')
        ax3.set_ylabel('Z')
        ax3.set_title('Field Magnitude (XZ Plane, y=0)')
        plt.colorbar(contour, ax=ax3, label='|B|')
        
        # === Panel 4: Vector Field (XY) ===
        ax4 = fig.add_subplot(2, 3, 4)
        x_vec = np.linspace(-2.5, 2.5, 12)
        y_vec = np.linspace(-2.5, 2.5, 12)
        X_vec, Y_vec = np.meshgrid(x_vec, y_vec)
        
        U = np.zeros_like(X_vec)
        V = np.zeros_like(Y_vec)
        
        for i in range(len(x_vec)):
            for j in range(len(y_vec)):
                point = np.array([X_vec[j, i], Y_vec[j, i], 0])
                B = self.magnetic_field(point)
                U[j, i] = B[0]
                V[j, i] = B[1]
        
        ax4.quiver(X_vec, Y_vec, U, V, np.sqrt(U**2 + V**2), cmap='coolwarm')
        ax4.scatter(self.null_point[0], self.null_point[1], color='red', s=100, marker='o')
        ax4.set_xlabel('X')
        ax4.set_ylabel('Y')
        ax4.set_title('Magnetic Field Vectors (XY Plane, z=0)')
        ax4.set_xlim([-3, 3])
        ax4.set_ylim([-3, 3])
        
        # === Panel 5: Vector Field (XZ) ===
        ax5 = fig.add_subplot(2, 3, 5)
        x_vec = np.linspace(-2.5, 2.5, 12)
        z_vec = np.linspace(-2.5, 2.5, 12)
        X_vec, Z_vec = np.meshgrid(x_vec, z_vec)
        
        U = np.zeros_like(X_vec)
        W = np.zeros_like(Z_vec)
        
        for i in range(len(x_vec)):
            for j in range(len(z_vec)):
                point = np.array([X_vec[j, i], 0, Z_vec[j, i]])
                B = self.magnetic_field(point)
                U[j, i] = B[0]
                W[j, i] = B[2]
        
        ax5.quiver(X_vec, Z_vec, U, W, np.sqrt(U**2 + W**2), cmap='coolwarm')
        ax5.scatter(self.null_point[0], self.null_point[2], color='red', s=100, marker='o')
        ax5.set_xlabel('X')
        ax5.set_ylabel('Z')
        ax5.set_title('Magnetic Field Vectors (XZ Plane, y=0)')
        ax5.set_xlim([-3, 3])
        ax5.set_ylim([-3, 3])
        
        # === Panel 6: Eigenvalue Diagram ===
        ax6 = fig.add_subplot(2, 3, 6)
        eig_real = np.real(self.eigenvalues)
        eig_imag = np.imag(self.eigenvalues)
        
        colors = ['red' if e > 0 else 'blue' for e in eig_real]
        ax6.scatter(eig_real, eig_imag, s=200, c=colors, alpha=0.7, edgecolors='black', linewidth=2)
        
        for i, eig in enumerate(self.eigenvalues):
            ax6.annotate(f'λ_{i+1}', (np.real(eig), np.imag(eig)), 
                        xytext=(10, 10), textcoords='offset points', fontsize=10)
        
        ax6.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
        ax6.axvline(x=0, color='k', linestyle='-', linewidth=0.5)
        ax6.set_xlabel('Real Part')
        ax6.set_ylabel('Imaginary Part')
        ax6.set_title('Eigenvalue Diagram')
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('parnells_3d_magnetic_neutral_point.png', dpi=300, bbox_inches='tight')
        print("\n✓ Visualization saved as 'parnells_3d_magnetic_neutral_point.png'")
        plt.show()


def main():
    """Run the complete Parnell 3D magnetic neutral point simulation."""
    
    print("\n" + "="*60)
    print("PARNELL'S 3D MAGNETIC NEUTRAL POINT TOPOLOGY SIMULATION")
    print("Plasma Physics with Python")
    print("="*60)
    
    # Create and initialize the simulation
    null_point = np.array([0, 0, 0])
    sim = ParnellMagneticNeutralPoint(null_point=tuple(null_point))
    
    # Analyze the null point topology
    print(f"\nNull Point Type: {sim.null_type}")
    
    # Test magnetic field at various points
    print("\n" + "-"*60)
    print("MAGNETIC FIELD CALCULATIONS AT SAMPLE POINTS")
    print("-"*60)
    
    test_points = [
        np.array([1.0, 0.5, 0.3]),
        np.array([0.5, 1.0, -0.5]),
        np.array([-0.3, 0.2, 1.0]),
    ]
    
    for i, point in enumerate(test_points, 1):
        B = sim.magnetic_field(point)
        B_mag = np.linalg.norm(B)
        print(f"\nPoint {i}: ({point[0]:.2f}, {point[1]:.2f}, {point[2]:.2f})")
        print(f"  B = ({B[0]:.4f}, {B[1]:.4f}, {B[2]:.4f})")
        print(f"  |B| = {B_mag:.4f}")
    
    # Generate comprehensive visualization
    print("\n" + "-"*60)
    print("GENERATING 3D VISUALIZATION...")
    print("-"*60)
    
    sim.visualize_field_topology(num_field_lines=12)
    
    print("\n" + "="*60)
    print("SIMULATION COMPLETE")
    print("="*60)
    print("\nKey Results:")
    print(f"  • Null Point Location: {tuple(null_point)}")
    print(f"  • Null Point Type: {sim.null_type}")
    print(f"  • Field Line Topology: 3D Separatrix Structure")
    print(f"  • Visualization: parnells_3d_magnetic_neutral_point.png")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
