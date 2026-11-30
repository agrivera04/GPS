clc; clear; close all;

% Constants
R_earth = 6378137.0;
g0      = 9.80665;

% Load uploaded SITL GPS log
gps_tbl = readtable('px4_sensor_gps_0_2.csv', 'VariableNamingRule', 'preserve');

t     = gps_tbl.timestamp ./ 1e6;
v_ned = [gps_tbl.vel_n_m_s, gps_tbl.vel_e_m_s, gps_tbl.vel_d_m_s];

% 1. Compute specific force (g-load) felt by the receiver at each GPS epoch
dt      = diff(t);
acc_kin = zeros(size(v_ned));
acc_kin(1, :)     = (v_ned(2, :) - v_ned(1, :)) / dt(1);
acc_kin(2:end-1,:) = (v_ned(3:end, :) - v_ned(1:end-2, :)) ./ (t(3:end) - t(1:end-2));
acc_kin(end, :)   = (v_ned(end, :) - v_ned(end-1, :)) / dt(end);

spec_force = acc_kin - [0, 0, g0];
g_load     = vecnorm(spec_force, 2, 2) / g0;
high_g     = g_load > 4.0;   % Epochs exceeding 4g dynamic limit (t = 1s to 3s)

% 2. Inject realistic baseline GNSS noise (u-blox NEO-M9N specs)
rng(42);
n_rows = height(gps_tbl);

pos_noise_ned = [1.5, 1.5, 2.5] .* randn(n_rows, 3);    % North, East, Down (m)
vel_noise_ned = [0.10, 0.10, 0.15] .* randn(n_rows, 3); % vN, vE, vD (m/s)

% 3. Inject severe high-g (>4g) PLL loss-of-lock spikes
n_hg = sum(high_g);
pos_noise_ned(high_g, :) = pos_noise_ned(high_g, :) + 25.0 .* randn(n_hg, 3);
vel_noise_ned(high_g, :) = vel_noise_ned(high_g, :) + 7.5  .* randn(n_hg, 3); % ~40 Hz L1 Doppler error

% 4. Apply NED position & velocity perturbations back to table columns
lat_rad = deg2rad(gps_tbl.latitude_deg);
gps_tbl.latitude_deg         = gps_tbl.latitude_deg  + rad2deg(pos_noise_ned(:, 1) ./ R_earth);
gps_tbl.longitude_deg        = gps_tbl.longitude_deg + rad2deg(pos_noise_ned(:, 2) ./ (R_earth .* cos(lat_rad)));
gps_tbl.altitude_msl_m       = gps_tbl.altitude_msl_m - pos_noise_ned(:, 3);
gps_tbl.altitude_ellipsoid_m = gps_tbl.altitude_ellipsoid_m - pos_noise_ned(:, 3);

v_ned_noisy = v_ned + vel_noise_ned;
gps_tbl.vel_n_m_s = v_ned_noisy(:, 1);
gps_tbl.vel_e_m_s = v_ned_noisy(:, 2);
gps_tbl.vel_d_m_s = v_ned_noisy(:, 3);
gps_tbl.vel_m_s   = vecnorm(v_ned_noisy, 2, 2);

% 5. Update receiver uncertainty & satellite tracking health metrics
gps_tbl.eph            = repmat(1.5, n_rows, 1);
gps_tbl.epv            = repmat(2.5, n_rows, 1);
gps_tbl.s_variance_m_s = repmat(0.15, n_rows, 1);

gps_tbl.eph(high_g)             = 25.0;
gps_tbl.epv(high_g)             = 35.0;
gps_tbl.s_variance_m_s(high_g)  = 7.5;
gps_tbl.satellites_used(high_g) = 5;   % Partial constellation loss during high-g turn

% Save degraded CSV
writetable(gps_tbl, 'px4_sensor_gps_0_2_fixed.csv');
fprintf('Saved px4_sensor_gps_0_2_fixed.csv (%d high-g epochs degraded).\n', n_hg);