
clc; clear; close all;


global imu_acc
global gnss_accuracy
global gnss_vel_acc
global last_v

nonlinear_error = 0.0025 * 9.81;
cross_axis_error = 0.025 * 9.81; 
imu_acc = sqrt(nonlinear_error^2 + cross_axis_error^2);
gnss_accuracy = 1.5;
gnss_vel_acc  = 0.15;

tf = 60;
delta_t = 0.1;


% Read data
data = table2array(readtable("turn.csv"));

tf = data(end,1);
delta_t = data(2,1) - data(1,1);
true_pos = data(:,2:4);
gps_pos = data(:,5:7);
gps_vel = data(:,8:10);
a = data(:,11:13);

last_v = gps_vel(1,:);

u = [gps_vel, a];

P0 = diag([gnss_accuracy^2, gnss_accuracy^2, gnss_accuracy^2]);
R = P0;
% Q = diag([gnss_vel_acc^2, gnss_vel_acc^2, gnss_vel_acc^2, imu_acc^2, imu_acc^2, imu_acc^2]);
Q = diag([imu_acc^2, imu_acc^2, imu_acc^2]);

x_hat = zeros(size(data,1),3);
x_hat(1,:) = true_pos(1,:);

P_hat = zeros(3,3,size(data,1));
P_hat(:,:,1) = P0;


% Run EKF
for i = 2:size(data,1)
    [x_bar, P_bar] = ekf_predict(x_hat(i-1,:), u(i,:), P_hat(:,:,i-1), Q, delta_t);
    [x_hat(i,:), P_hat(:,:,i)] = ekf_update(x_bar, gps_pos(i,:), P_bar, R);

end



% Plot real trajectory
figure;
hold on;
plot3(true_pos(:,1), true_pos(:,2), true_pos(:,3));
plot3(gps_pos(:,1), gps_pos(:,2), gps_pos(:,3), '.');
plot3(x_hat(:,1), x_hat(:,2), x_hat(:,3), '.', 'Color', 'g');
view(3);

rmse_gps = sqrt( sum(sum((true_pos(:,:) - gps_pos(:,:)).^2)) / (size(data,1)*3) );
rmse = sqrt( sum(sum((true_pos(:,:) - x_hat(:,:)).^2)) / (size(data,1)*3) );


val = 0;
val2 = 0;

% Error calculation
for i = 1:size(data,1)
    val = val + (norm(true_pos(i,:))^2 - norm(gps_pos(i,:)))^2;
    val2 = val2 + (norm(true_pos(i,:))^2 - norm(x_hat(i,:)))^2;
end

disp(sqrt(val/(3*size(data,1))));
disp(sqrt(val2/(3*size(data,1))));





function [x_bar, P_bar] = ekf_predict(x_cur, u, P, Q, delta_t)
    F = eye(3);

    x_bar = dynamics_trans(x_cur, u, delta_t);
    P_bar = F * P * F' + 0.5 .* delta_t^2 .* Q;

end


function [x_hat, P_hat] = ekf_update(x_bar, x_gnss, P_bar, R)
    H = eye(3);

    dx = x_gnss - x_bar;

    K = P_bar * H' * inv(R + H * P_bar * H');  % Kalman gain

    x_hat = x_bar' + K * dx';
    P_hat = (eye(3) - K * H) * P_bar;

end


% Predict based on dynamics
function x = dynamics_trans(x_cur, u, delta_t)
    global last_v

    v = u(1:3);
    a = u(4:6);

    v = last_v + a .* delta_t;
    last_v = v;

    x_no_noise = x_cur + 0.5 .* a .* delta_t^2 + v .* delta_t;

    % sigma_a = nonlinear_error .* a ./ 3;
    % noise = mvnrnd(zeros(1,3), sigma_a.^2);
    % x = x_no_noise + 0.5 .* noise .* delta_t^2;

    x = x_no_noise;
end


% Predict based on GNSS
function x = gnss_pred(x_cur, x_gnss)
    sigma_g = zeros(3,1);
    sigma_g(:,1) = gnss_accuracy;
    noise = mvnrnd(zeros(1,3), sigma_g.^2);

    x = x_cur + noise;
end


