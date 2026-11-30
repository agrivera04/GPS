clc; clear; close all;

% Sensor noise parameters (ICM-42688-P IMU & GNSS)
nonlinear_error  = 0.001 * 9.80665;
cross_axis_error = 0.02  * 9.80665;
imu_acc          = sqrt(nonlinear_error^2 + cross_axis_error^2);
gnss_accuracy    = 3.0;
gnss_vel_acc     = 0.05;

% Read data
ground_truth_data = table2array(readtable("groundtruth.csv"));
imu_data          = table2array(readtable('px4_sensor_combined_0.csv'));
gps_data          = table2array(readtable('px4_sensor_gps_0_2_fixed.csv'));

times_imu = imu_data(:,1) ./ 1e6;
times_gps = gps_data(:,1) ./ 1e6;

% Interpolate ground truth onto IMU timestamps (for attitude & post-hoc evaluation only)
new_ground_truth = interp1(ground_truth_data(:, 1), ground_truth_data, times_imu, 'linear');

% Find first valid GPS fix at or after times_imu(1)
num_gps   = size(gps_data, 1);
gps_index = 1;
while gps_index <= num_gps && times_gps(gps_index) < times_imu(1)
    gps_index = gps_index + 1;
end

% Anchor local NED origin (0,0,0) on the FIRST VALID GPS FIX (no ground truth used)
lat0  = gps_data(gps_index, 3);
long0 = gps_data(gps_index, 4);
alt0  = gps_data(gps_index, 5);

% Convert GPS measurements to local NED
[x,y,z] = latToX(gps_data(:,3), gps_data(:,4), gps_data(:,5), lat0, long0, alt0);
gps_pos = [x,y,z];
gps_vel = gps_data(:,18:20);

% Convert ground truth into the SAME GPS-anchored NED frame (for plotting/error only)
[x,y,z]  = latToX(new_ground_truth(:,2), new_ground_truth(:,3), new_ground_truth(:,4), lat0, long0, alt0);
true_pos = [x,y,z];

% Add reproducible GNSS noise
rng(42);
gps_pos = gps_pos + gnss_accuracy .* randn(size(gps_pos));
gps_vel = gps_vel + gnss_vel_acc  .* randn(size(gps_vel));

% Extract IMU body accelerations and rotate to local NED (gravity removed)
a = imu_data(:,7:9);
r = new_ground_truth(:,8);
p = new_ground_truth(:,9);
y = new_ground_truth(:,10);

[a1,a2,a3] = accToNED(a,r,p,y);
u = [a1, a2, a3];

% Initial & measurement covariance matrices
P0 = diag([gnss_accuracy^2, gnss_accuracy^2, gnss_accuracy^2, ...
           gnss_vel_acc^2,  gnss_vel_acc^2,  gnss_vel_acc^2]);
R  = P0;

% Align EKF start index with the first valid GPS timestamp (t = 1.000 s)
start_imu_idx = find(times_imu >= times_gps(gps_index), 1, 'first');

mu_hat = NaN(size(times_imu,1), 6);
mu_hat(start_imu_idx, 1:3) = gps_pos(gps_index, :);
mu_hat(start_imu_idx, 4:6) = gps_vel(gps_index, :);
gps_index = gps_index + 1;  % Advance to the second GPS fix

P_hat = zeros(6, 6, size(times_imu,1));
P_hat(:, :, start_imu_idx) = P0;

% Run Multi-Rate EKF
for i = (start_imu_idx + 1):size(times_imu,1)
    delta_t = times_imu(i) - times_imu(i-1);
    u_avg   = 0.5 * (u(i-1,:) + u(i,:));

    % Scale process noise dynamically during high-g maneuvers / accelerometer saturation
    sigma_a = imu_acc + 0.05 * norm(u_avg);
    Q       = (sigma_a^2) * eye(6);

    [mu_bar, P_bar] = ekf_predict(mu_hat(i-1,:), u_avg, P_hat(:,:,i-1), Q, delta_t);

    if gps_index <= num_gps && times_gps(gps_index) <= times_imu(i)
        [mu_hat(i,:), P_hat(:,:,i)] = ekf_update(mu_bar, [gps_pos(gps_index,:), gps_vel(gps_index,:)], P_bar, R);
        gps_index = gps_index + 1;
    else
        mu_hat(i,:)  = mu_bar;
        P_hat(:,:,i) = P_bar;
    end
end

% Plot trajectories
figure;
hold on; grid on;
plot3(true_pos(start_imu_idx:end,1), true_pos(start_imu_idx:end,2), true_pos(start_imu_idx:end,3), 'b',  'LineWidth', 1.5);
plot3(gps_pos(:,1),                  gps_pos(:,2),                  gps_pos(:,3),                  'r.', 'MarkerSize', 10);
plot3(mu_hat(:,1),                   mu_hat(:,2),                   mu_hat(:,3),                   'g.', 'MarkerSize', 4);
legend('Ground Truth', 'Noisy GPS', 'EKF Estimate');
xlabel('North (m)'); ylabel('East (m)'); zlabel('Down (m)');
title('3D Trajectory: Ground Truth vs. GPS vs. EKF');
view(3);

% Timestamp-aligned error calculation
valid_gps   = (times_gps >= times_imu(start_imu_idx)) & (times_gps <= times_imu(end));
true_at_gps = interp1(times_imu, true_pos, times_gps(valid_gps), 'linear');

gps_mean_err = mean(vecnorm(true_at_gps - gps_pos(valid_gps,:), 2, 2));
kf_mean_err  = mean(vecnorm(true_pos(start_imu_idx:end,:) - mu_hat(start_imu_idx:end,1:3), 2, 2));

fprintf('GPS mean error:    %.2f m\n', gps_mean_err);
fprintf('Kalman mean error: %.2f m\n', kf_mean_err);
fprintf('Error reduced by:  %.2f%%\n', 100 * (gps_mean_err - kf_mean_err) / gps_mean_err);

%% Helper Functions
function [x_bar, P_bar] = ekf_predict(x_cur, u_cur, P, Q, delta_t)
    F = eye(6);
    F(1,4) = delta_t;
    F(2,5) = delta_t;
    F(3,6) = delta_t;

    acc_trans = 0.25 .* delta_t^4;
    vel_trans = delta_t^2;
    Q_trans = [acc_trans, acc_trans, acc_trans, ...
               vel_trans, vel_trans, vel_trans];

    x_bar = dynamics_trans(x_cur, u_cur, delta_t);
    P_bar = F * P * F' + Q_trans .* Q;
end

function [mu_hat, P_hat] = ekf_update(mu_bar, mu_gnss, P_bar, R)
    H   = eye(6);
    dmu = mu_gnss - mu_bar;

    K      = P_bar * H' / (R + H * P_bar * H');
    mu_hat = (mu_bar' + K * dmu')';
    P_hat  = (eye(6) - K * H) * P_bar;
end

function mu = dynamics_trans(mu_cur, u_cur, delta_t)
    x = mu_cur(1:3);
    v = mu_cur(4:6);
    a = u_cur;

    mu = [x + 0.5 .* a .* delta_t^2 + delta_t .* v, ...
          v + delta_t .* a];
end

function [n,e,d] = latToX(lat, long, alt, lat0, long0, alt0)
    a  = 6378137.0;
    e2 = 0.00669437999014;

    N0 = a / sqrt(1 - e2 * sind(lat0)^2);
    x0 = (N0 + alt0) * cosd(lat0) * cosd(long0);
    y0 = (N0 + alt0) * cosd(lat0) * sind(long0);
    z0 = (N0 * (1 - e2) + alt0) * sind(lat0);

    N = a ./ sqrt(1 - e2 .* sind(lat).^2);
    x = (N + alt) .* cosd(lat) .* cosd(long) - x0;
    y = (N + alt) .* cosd(lat) .* sind(long) - y0;
    z = (N .* (1 - e2) + alt) .* sind(lat) - z0;

    n = -sind(lat0)*cosd(long0) .* x - sind(lat0)*sind(long0) .* y + cosd(lat0) .* z;
    e = -sind(long0)            .* x + cosd(long0)            .* y;
    d = -cosd(lat0)*cosd(long0) .* x - cosd(lat0)*sind(long0) .* y - sind(lat0) .* z;
end

function [a_n, a_e, a_d] = accToNED(a, r, p, y)
    a1 = a(:,1); a2 = a(:,2); a3 = a(:,3);

    a_n = cosd(p).*cosd(y).*a1 + ...
          (sind(r).*sind(p).*cosd(y) - cosd(r).*sind(y)).*a2 + ...
          (cosd(r).*sind(p).*cosd(y) + sind(r).*sind(y)).*a3;

    a_e = cosd(p).*sind(y).*a1 + ...
          (sind(r).*sind(p).*sind(y) + cosd(r).*cosd(y)).*a2 + ...
          (cosd(r).*sind(p).*sind(y) - sind(r).*cosd(y)).*a3;

    a_d = -sind(p).*a1 + sind(r).*cosd(p).*a2 + cosd(r).*cosd(p).*a3 + 9.80665;
end