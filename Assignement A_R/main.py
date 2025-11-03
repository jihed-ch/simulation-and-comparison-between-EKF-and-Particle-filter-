import numpy as np
import matplotlib.pyplot as plt

# import filters
from kalman import ExtendedKalmanFilter
from partical import ParticleFilter  # assuming you have this module


#addjusting the full simulation time and time step 

SIM_TIME = 20.0
DT = 0.1


# make robot move in a circle
def get_nominal_control(t):
    v = 1.0
    w = 0.1
    theta = (w * t) % (2 * np.pi)
    return v, theta


# noise
ALPHA_V = 0.05
ALPHA_THETA = 0.02
SIGMA_Z = 0.1

# beacon locations
BEACONS = {
    "1_beacon": np.array([[5.0, 5.0]]),
    "2_beacons": np.array([[5.0, 5.0],
                           [1.0, 10.0]]),
    "3_beacons": np.array([[5.0, 5.0],
                           [1.0, 10.0],
                           [8.0, 12.0]])
}

# starting positions
TRUE_INITIAL_POS = np.array([0.0, 0.0])
EKF_INITIAL_POS = np.array([0.5, 0.5])
EKF_INITIAL_COV = np.diag([0.5, 0.5])

# particle filter setup
NUM_PARTICLES = 1000
PF_WORLD_BOUNDS = [-2, 15, -2, 15]


# --- helper to plot results ---
def plot_results(name, true_path, ekf_path, pf_path, beacons, ekf_err, pf_err, time_steps):
    true_path = np.array(true_path)
    ekf_path = np.array(ekf_path)
    pf_path = np.array(pf_path)

    # path plot
    plt.figure(figsize=(10, 8))
    plt.plot(true_path[:, 0], true_path[:, 1], 'b-', label='True')
    plt.plot(ekf_path[:, 0], ekf_path[:, 1], 'r--', label='EKF')
    plt.plot(pf_path[:, 0], pf_path[:, 1], 'g:', label='PF')
    plt.scatter(beacons[:, 0], beacons[:, 1], c='k', marker='^', s=80, label='Beacons')
    plt.title(f"Paths: {name}")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.axis('equal')
    plt.grid(True)

    # error plot
    plt.figure(figsize=(10, 5))
    plt.plot(time_steps, ekf_err, 'r-', label='EKF error')
    plt.plot(time_steps, pf_err, 'g-', label='PF error')
    plt.title(f"Error over time: {name}")
    plt.xlabel("Time (s)")
    plt.ylabel("Error (m)")
    plt.legend()
    plt.grid(True)


# --- main simulation ---
def run_simulation(name, beacons):
    print(f"\nRunning simulation: {name}")

    true_pos = TRUE_INITIAL_POS.copy()
    ekf = ExtendedKalmanFilter(EKF_INITIAL_POS, EKF_INITIAL_COV)
    pf = ParticleFilter(NUM_PARTICLES, *PF_WORLD_BOUNDS)

    times = []
    true_path = []
    ekf_path = []
    pf_path = []
    ekf_err = []
    pf_err = []

    for t in np.arange(0, SIM_TIME, DT):
        v_nom, theta_nom = get_nominal_control(t)

        # add noise
        v_noise = np.random.normal(0, ALPHA_V * v_nom**2)
        theta_noise = np.random.normal(0, ALPHA_THETA * v_nom**2)

        v_true = v_nom + v_noise
        theta_true = theta_nom + theta_noise

        # move robot
        true_pos = true_pos + np.array([
            v_true * np.cos(theta_true) * DT,
            v_true * np.sin(theta_true) * DT
        ])

        # predict
        ekf.predict(v_nom, theta_nom, [ALPHA_V, ALPHA_THETA], DT)
        pf.predict(v_nom, theta_nom, [ALPHA_V, ALPHA_THETA], DT)

        # measurements
        for b in beacons:
            true_dist = np.linalg.norm(true_pos - b)
            z = true_dist + np.random.normal(0, SIGMA_Z)
            ekf.update(z, b, SIGMA_Z)
            pf.update(z, b, SIGMA_Z)

        # log
        times.append(t)
        true_path.append(true_pos.copy())
        ekf_state, _ = ekf.get_state()
        ekf_path.append(ekf_state.copy())
        pf_state = pf.get_estimated_position()
        pf_path.append(pf_state.copy())

        ekf_err.append(np.linalg.norm(true_pos - ekf_state))
        pf_err.append(np.linalg.norm(true_pos - pf_state))

    plot_results(name, true_path, ekf_path, pf_path, beacons, ekf_err, pf_err, times)


# --- run all cases ---
if __name__ == "__main__":
    run_simulation("1_beacon", BEACONS["1_beacon"])
    run_simulation("2_beacons", BEACONS["2_beacons"])
    run_simulation("3_beacons", BEACONS["3_beacons"])
    print("\n finally I've finished running all simulations :)  ")
    plt.show()



