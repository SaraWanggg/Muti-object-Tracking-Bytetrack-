"""
Kalman Filter for object tracking.
State vector: [x, y, w, h, vx, vy, vw, vh]
"""
import numpy as np

class KalmanFilter:
    def __init__(self, x, p, q, r, a, h):
        """
        Initialize Kalman Filter.
        
        Args:
            x: Initial state vector (8x1)
            p: Initial uncertainty covariance (8x8)
            q: Process noise covariance (8x8)
            r: Measurement noise covariance (4x4)
            a: State transition matrix (8x8)
            h: Measurement matrix (4x8)
        """
        self.xk = x  # current state
        self.P = p   # uncertainty covariance
        self.Q = q   # process noise covariance
        self.R = r   # measurement noise covariance
        self.A = a   # state transition matrix
        self.H = h   # measurement matrix

    def predict(self):
        """Predict the next state."""
        xk_p = np.dot(self.A, self.xk)
        pk_p = np.dot(np.dot(self.A, self.P), self.A.T) + self.Q
        self.pk_p = pk_p
        self.xk_p = xk_p

    def kalman_gain(self):
        """Calculate the Kalman gain."""
        Kk = np.dot(
            np.dot(self.pk_p, self.H.T),
            np.linalg.inv(np.dot(np.dot(self.H, self.pk_p), self.H.T) + self.R)
        )
        return Kk

    def estimate(self, zk):
        """
        Update estimate with measurement.
        
        Args:
            zk: Measurement vector (4x1) - [x, y, w, h]
        
        Returns:
            xk: Updated state
            pk: Updated covariance
        """
        xk = self.xk_p + np.dot(self.kalman_gain(), (zk - np.dot(self.H, self.xk_p)))
        pk = self.pk_p - np.dot(np.dot(self.kalman_gain(), self.H), self.pk_p)

        # Update internal state
        self.xk = xk
        self.P = pk
        return xk, pk

    def update(self, zk):
        """
        Predict and update in one step.
        
        Args:
            zk: Measurement vector (4x1) - [x, y, w, h]
        
        Returns:
            Updated state vector
        """
        self.predict()
        return self.estimate(zk)

    def get_state(self):
        """Get current state estimate (position only)."""
        return self.xk[:4] 

    def get_velocity(self):
        """Get current velocity estimate."""
        return self.xk[4:]  


def create_kalman_filter(initial_bbox, dt=1):
    """
    Factory function to create a Kalman Filter with standard parameters.
    
    Args:
        initial_bbox: Initial bounding box [x, y, w, h]
        dt: Time step (default: 1 frame)
    
    Returns:
        Initialized KalmanFilter instance
    """
    # Process noise covariance
    Q = np.eye(8)
    
    # Measurement noise covariance
    R = np.eye(4)
    
    # State transition matrix (constant velocity model)
    A = np.array([
        [1, 0, 0, 0, dt, 0, 0, 0],
        [0, 1, 0, 0, 0, dt, 0, 0],
        [0, 0, 1, 0, 0, 0, dt, 0],
        [0, 0, 0, 1, 0, 0, 0, dt],
        [0, 0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 1]
    ])
    
    # Measurement matrix (we only observe position, not velocity)
    H = np.array([
        [1, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0, 0]
    ])
    
    # Initial uncertainty covariance
    P = np.eye(8)
    
    # Initial state: [x, y, w, h, 0, 0, 0, 0] (zero velocity)
    x0 = np.concatenate([initial_bbox, np.zeros(4)])
    
    return KalmanFilter(x0, P, Q, R, A, H)
