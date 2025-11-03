
import numpy as np

class ParticleFilter:
    
    
    def __init__(self, num_particles, x_min, x_max, y_min, y_max):
        
        
# starting with a unifor, beleif and we define the num of particles and the world bounds
        self.N = num_particles
        self.particles = np.empty((self.N, 2))  
        self.weights = np.ones(self.N) / self.N
        
        # Initialize particles uniformly within the given bounds ( the robot beleif can be anywhere )
        self.particles[:, 0] = np.random.uniform(x_min, x_max, self.N)
        self.particles[:, 1] = np.random.uniform(y_min, y_max, self.N)
        
        # Threshold for resampling 
        self.N_eff_threshold = self.N / 2.0


# ---------------- the motion update  -----------------



    def predict(self, v_nominal, theta_nominal, motion_params, dt):
        
        alpha_v, alpha_theta = motion_params
        
        # --- 1. GET NOISE STANDARD DEVIATIONS  
      
        std_dev_v = alpha_v * v_nominal**2
        std_dev_theta = alpha_theta * v_nominal**2
        
        # --- 2. GENERATE NOISY INPUTS FOR ALL PARTICLES 


        # Generate N independent noise samples


        v_noise = np.random.normal(0.0, std_dev_v, self.N)
        theta_noise = np.random.normal(0.0, std_dev_theta, self.N)
        
        # Apply noise to the nominal control input
        v_noisy = v_nominal + v_noise
        theta_noisy = theta_nominal + theta_noise
        
        # --- 3. MOVE ALL PARTICLES ---
        # Apply the motion model to each particle using its unique noisy input
        dx = v_noisy * np.cos(theta_noisy) * dt
        dy = v_noisy * np.sin(theta_noisy) * dt
        
        self.particles[:, 0] += dx
        self.particles[:, 1] += dy

    def update(self, measurement, beacon_pos, measurement_std_dev):
        
        
        # --- 1. CALCULATE MEASUREMENT LIKELIHOOD FOR ALL PARTICLES ---
        
        # Get particle positions
        x_p = self.particles[:, 0]
        y_p = self.particles[:, 1]
        
        # Get beacon position
        m_x, m_y = beacon_pos
        
        # Calculate the predicted measurement (distance) for each particle
        z_pred = np.sqrt((x_p - m_x)**2 + (y_p - m_y)**2)
        
        # --- 2. CALCULATE LIKELIHOOD ---
        # This is the Probability Density Function (PDF) of a Gaussian
        # P(z | particle_state)
        variance_z = measurement_std_dev**2
        norm_const = 1.0 / np.sqrt(2.0 * np.pi * variance_z)
        exponent = -0.5 * ((measurement - z_pred)**2) / variance_z
        
        likelihood = norm_const * np.exp(exponent)
        
        # --- 3. UPDATE WEIGHTS ---
        # Add a small epsilon to prevent weights from becoming zero
        self.weights *= (likelihood + 1e-30) 
        
        # --- 4. NORMALIZE WEIGHTS ---
        total_weight = np.sum(self.weights)
        if total_weight < 1e-30:
            # All particles have zero weight. This is bad.
            # Re-initialize weights to prevent collapse.
            self.weights = np.ones(self.N) / self.N
        else:
            self.weights /= total_weight
            
        # --- 5. CHECK FOR RESAMPLING ---
        self._check_resample()

    def _check_resample(self):
       
        # Calculate effective number of particles
        N_eff = 1.0 / np.sum(self.weights**2)
        
        if N_eff < self.N_eff_threshold:
            self._resample()

    def _resample(self):
       
        # Use numpy's built-in choice function for simplicity
        # It samples 'indices' from [0...N-1] with probabilities 'self.weights'
        indices = np.random.choice(
            np.arange(self.N),
            size=self.N,
            replace=True,
            p=self.weights
        )
        
        # Create the new particle set from the chosen indices
        self.particles = self.particles[indices]
        
        # Reset weights to be uniform after resampling
        self.weights = np.ones(self.N) / self.N

    def get_estimated_position(self):
       
        x_est = np.average(self.particles[:, 0], weights=self.weights)
        y_est = np.average(self.particles[:, 1], weights=self.weights)
        
        return np.array([x_est, y_est])

    def get_particles_and_weights(self):
        
        return self.particles, self.weights