
clc; clear; close all;


global imu_acc
global gnss_accuracy
global gnss_vel_acc

nonlinear_error = 0.0025 * 9.81;
cross_axis_error = 0.025 * 9.81; 
imu_acc = sqrt(nonlinear_error^2 + cross_axis_error^2);
gnss_accuracy = 1.5;
gnss_vel_acc  = 0.15;

tf = 60;
delta_t = 0.1;


% Read data
ground_truth_data = table2array(readtable("groundtruth.csv"));
imu_data = table2array(readtable('px4_sensor_combined_0.csv'));
gps_data = table2array(readtable('px4_sensor_gps_0.csv'));



tf = ground_truth_data(end,1);
delta_t = ground_truth_data(2,1) - ground_truth_data(1,1);

% Data conversion
lat = ground_truth_data(:,2);
long = ground_truth_data(:,3);
alt = ground_truth_data(:,4);
[x,y,z] = latToX(lat, long, alt);

true_pos = [x,y,z];

lat = gps_data(:,3);
long = gps_data(:,4);
alt = gps_data(:,5);
[x,y,z] = latToX(lat, long, alt);

gps_pos = [x,y,z];
gps_vel = gps_data(:,18:20);


figure;
hold on;
plot3(true_pos(:,1), true_pos(:,2), true_pos(:,3));
plot3(gps_pos(:,1), gps_pos(:,2), gps_pos(:,3), '.');
view(3);

%%

gps_vel = data(:,8:10);


a = 1;

u = a;

P0 = diag([gnss_accuracy^2, gnss_accuracy^2, gnss_accuracy^2, gnss_vel_acc^2, gnss_vel_acc^2, gnss_vel_acc^2]);
R = P0;
% Q = diag([gnss_vel_acc^2, gnss_vel_acc^2, gnss_vel_acc^2, imu_acc^2, imu_acc^2, imu_acc^2]);
Q = diag([imu_acc^2, imu_acc^2, imu_acc^2, imu_acc^2, imu_acc^2, imu_acc^2]);

mu_hat = zeros(size(data,1),6);
mu_hat(1,1:3) = true_pos(1,:);
mu_hat(1,4:6) = gps_vel(1,:);

P_hat = zeros(6,6,size(data,1));
P_hat(:,:,1) = P0;


% Run EKF
for i = 2:size(data,1)
    [mu_bar, P_bar] = ekf_predict(mu_hat(i-1,:), u(i,:), P_hat(:,:,i-1), Q, delta_t);
    [mu_hat(i,:), P_hat(:,:,i)] = ekf_update(mu_bar, [gps_pos(i,:), gps_vel(i,:)], P_bar, R);

end



% Plot real trajectory
figure;
hold on;
plot3(true_pos(:,1), true_pos(:,2), true_pos(:,3));
plot3(gps_pos(:,1), gps_pos(:,2), gps_pos(:,3), '.');
plot3(mu_hat(:,1), mu_hat(:,2), mu_hat(:,3), '.', 'Color', 'g');
view(3);


% Error calculation
val = 0;
val2 = 0;
for i = 1:size(data,1)
    val = val + sqrt( (true_pos(i,1) - gps_pos(i,1))^2 + (true_pos(i,2) - gps_pos(i,2))^2 + (true_pos(i,3) - gps_pos(i,3))^2 );
    val2 = val2 + sqrt( (true_pos(i,1) - mu_hat(i,1))^2 + (true_pos(i,2) - mu_hat(i,2))^2 + (true_pos(i,3) - mu_hat(i,3))^2 );

    % val = val + (norm(true_pos(i,:)).^2 - (gps_pos(i,:)).^2);
    % val2 = val2 + (norm(true_pos(i,:)).^2 - (mu_hat(i,1:3)).^2);
end

fprintf('GPS mean error: %.2f\n', val/(size(data,1)));
fprintf('Kalman mean error: %.2f\n', val2/(size(data,1)));
fprintf('Error reduced by: %.2f%%\n', 100 * (val/(size(data,1))) / (val2/(size(data,1))));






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
    H = eye(6);

    dmu = mu_gnss - mu_bar;

    K = P_bar * H' * inv(R + H * P_bar * H');  % Kalman gain

    mu_hat = mu_bar' + K * dmu';
    P_hat = (eye(6) - K * H) * P_bar;

end


% Predict based on dynamics
function mu = dynamics_trans(mu_cur, u_cur, delta_t)
    x = mu_cur(1:3);
    v = mu_cur(4:6);
    a = u_cur;
    
    mu_no_noise = zeros(1,6);
    mu_no_noise(1:3) = x + 0.5 .* a .* delta_t^2 + delta_t .* v;
    mu_no_noise(4:6) = v + delta_t .* a;

    mu = mu_no_noise;
end




function [x,y,z] = latToX(lat,long,alt)
    a = 6378137;
    e2 = 0.00669437999014;
    x = zeros(size(lat,1),1);
    y = zeros(size(lat,1),1);
    z = zeros(size(lat,1),1);
    
    N = a / sqrt(1-e2*(sin(lat(1)*pi/180)^2));
    x(1) = (N + alt(1)) * cos(lat(1)*pi/180) * cos(long(1)*pi/180);
    y(1) = (N + alt(1)) * cos(lat(1)*pi/180) * sin(long(1)*pi/180);
    z(1) = (N*(1-e2) + alt(1)) * sin(lat(1)*pi/180);

    for i = 2:size(lat,1)
        N = a / sqrt(1-e2*(sin(lat(i)*pi/180)^2));
        x(i) = (N + alt(i)) * cos(lat(i)*pi/180) * cos(long(i)*pi/180) - x(1);
        y(i) = (N + alt(i)) * cos(lat(i)*pi/180) * sin(long(i)*pi/180) - y(1);
        z(i) = (N*(1-e2) + alt(i)) * sin(lat(i)*pi/180) - z(1);
    end

    x(1) = 0;
    y(1) = 0;
    z(1) = 0;

    
    x = -sin(lat.*pi./180) .* cos(long.*pi./180) .* x - sin(lat.*pi./180) .* sin(long.*pi./180) .* y + cos(lat.*pi./180) .* z;
    y = -sin(long.*pi./180) .* x + cos(long.*pi./180) .* y;
    z = -cos(lat.*pi./180) .* cos(long.*pi./180) .* x - cos(lat.*pi./180) .* sin(long.*pi./180) .* y - sin(lat.*pi./180) .* z;


end

function [a_n, a_e, a_d] = accToNED(a1,a2,a3,r,p,y)
    a_n = cos(p.*pi./180) .* cos(y.*pi./180) .* a1 + ...
          (sin(r.*pi./180).*sin(p.*pi./180).*cos(y.*pi./180) - cos(r.*pi./180).*sin(y.*pi./180)) .* a2 + ...
          (cos(r.*pi./180).*sin(p.*pi./180).*cos(y.*pi./180) + sin(r.*pi./180).*sin(y.*pi./180)) .* a3;

    a_e = cos(p.*pi./180) .* sin(y.*pi./180) .* a1 + ...
          (sin(r.*pi./180).*sin(p.*pi./180).*sin(y.*pi./180) + cos(r.*pi./180).*cos(y.*pi./180)) .* a2 + ...
          (cos(r.*pi./180).*sin(p.*pi./180).*sin(y.*pi./180) - sin(r.*pi./180).*cos(y.*pi./180)) .* a3;

    a_d = -sin(p.*pi./180) .* a1 + sin(r.*pi./180).*cos(p.*pi./180) .* a2 + cos(r.*pi./180).*cos(p.*pi./180) .* a3 + 9.81;∫
end