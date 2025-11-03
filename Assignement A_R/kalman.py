# ekf.py
# Implements the Extended Kalman Filter for the Autonomous Robotics assignment

import numpy as np

class ExtendedKalmanFilter:
    """
    Implements an Extended Kalman Filter for 2D robot localization.
    
    State: [x, y]
    Control: [v, theta]
    Measurement: [distance_to_beacon]
    """
    
    def __init__(self, initial_state, initial_covariance):
        """
        Initializes the filter.
        
        :param initial_state: (np.array) [x, y] initial state estimate.
        :param initial_covariance: (np.array) 2x2 initial covariance matrix P.
        """
        # Ensure state is a 1D array of 2 elements, e.g., np.array([x, y])
        self.state = initial_state.flatten()
        
        # Ensure covariance is a 2x2 matrix
        self.covariance = initial_covariance
        
       

    def predict(self, v_nominal, theta_nominal, motion_params, dt):
        """
        Performs the EKF predict step (motion update).
        
        :param v_nominal: The nominal velocity (proprioceptive data).
        :param theta_nominal: The nominal angle (proprioceptive data).
        :param motion_params: A list or tuple [alpha_v, alpha_theta].
        :param dt: The time step.
        """
        alpha_v, alpha_theta = motion_params
        
        # --- 1. PREDICT STATE (using the motion model) ---
        # State transition function g(x_t-1, u_t)
        # x_t = x_t-1 + v*cos(theta)*dt
        # y_t = y_t-1 + v*sin(theta)*dt
        dx = v_nominal * np.cos(theta_nominal) * dt
        dy = v_nominal * np.sin(theta_nominal) * dt
        
        self.state = self.state + np.array([dx, dy])
        
        # --- 2. CALCULATE MOTION JACOBIAN (F) ---
        # Jacobian of motion model w.r.t. state [x, y]
        # F = [[dg/dx, dg/dy]]
        # Here, g(x,y,...) does not depend on x or y, so:
        # F = [[1, 0], [0, 1]]
        F = np.identity(2)

        # --- 3. CALCULATE MOTION NOISE COVARIANCE (Q) ---
        
        # Calculate variances in *control space* (v, theta)
        # REMEMBER: We must square the standard deviations from the slide.
        variance_v = (alpha_v * v_nominal**2)**2
        variance_theta = (alpha_theta * v_nominal**2)**2
        
        # Covariance matrix in control space
        M = np.diag([variance_v, variance_theta])
        
        # Calculate Jacobian of motion model w.r.t. *control inputs* [v, theta]
        # G = [[dx/dv, dx/d_theta],
        #      [dy/dv, dy/d_theta]]
        c_theta = np.cos(theta_nominal)
        s_theta = np.sin(theta_nominal)
        
        G = np.array([
            [c_theta * dt, -v_nominal * s_theta * dt],
            [s_theta * dt,  v_nominal * c_theta * dt]
        ])
        
        # Project noise from control space to state space: Q = G * M * G.T
        Q = G @ M @ G.T

        # --- 4. PREDICT COVARIANCE ---
        # P_t|t-1 = F * P_t-1|t-1 * F.T + Q
        self.covariance = F @ self.covariance @ F.T + Q

    def update(self, measurement, beacon_pos, measurement_std_dev):
        """
        Performs the EKF update step (measurement update).
        
        :param measurement: The range (distance) measurement z.
        :param beacon_pos: The [x, y] position of the beacon (m).
        :param measurement_std_dev: The standard deviation of the measurement (sigma_z).
        """
        
        # --- 1. CALCULATE PREDICTED MEASUREMENT ---
        # h(x_t|t-1)
        x, y = self.state
        m_x, m_y = beacon_pos
        
        dx = x - m_x
        dy = y - m_y
        
        # Add a small epsilon to prevent divide-by-zero if q is 0
        q = np.sqrt(dx**2 + dy**2) + 1e-9 
        
        z_pred = q

        # --- 2. CALCULATE MEASUREMENT JACOBIAN (H) ---
        # Jacobian of measurement model w.r.t. state [x, y]
        # H = [[dz/dx, dz/dy]]
        H = np.array([[dx/q, dy/q]]) # Shape (1, 2)

        # --- 3. CALCULATE MEASUREMENT NOISE COVARIANCE (R) ---
        # REMEMBER: We must square the standard deviation.
        R = np.array([[measurement_std_dev**2]]) # Shape (1, 1)

        # --- 4. CALCULATE INNOVATION AND KALMAN GAIN ---
        
        # Innovation (residual)
        y_residual = measurement - z_pred # This is a scalar
        
        # Innovation covariance: S = H * P * H.T + R
        S = H @ self.covariance @ H.T + R # S is (1, 1) matrix
        
        # Kalman Gain: K = P * H.T * inv(S)
        K = self.covariance @ H.T @ np.linalg.inv(S) # K is (2, 1) matrix

        # --- 5. UPDATE STATE ---
        # x_t|t = x_t|t-1 + K * y
        update_vector = K * y_residual # (2, 1) matrix
        self.state = self.state + update_vector.flatten() # flatten to [x, y]

        # --- 6. UPDATE COVARIANCE ---
        # P_t|t = (I - K * H) * P_t|t-1
        I = np.identity(2)
        self.covariance = (I - K @ H) @ self.covariance

    def get_state(self):
        """
        Returns the current state and covariance.
        """
        return self.state, self.covariance
