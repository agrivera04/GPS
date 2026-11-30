
clc; clear; close all;


global imu_acc
global gnss_accuracy
global gnss_vel_acc

nonlinear_error = 0.001;
cross_axis_error = 0.02; 
imu_acc = sqrt(nonlinear_error^2 + cross_axis_error^2);
gnss_accuracy = 1.0;
gnss_vel_acc  = 0.25;

tf = 60;
delta_t = 0.1;


% Read data
ground_truth_data = table2array(readtable("groundtruth.csv"));
imu_data = table2array(readtable('px4_sensor_combined_0.csv'));
gps_data = table2array(readtable('px4_sensor_gps_0.csv'));

times_imu = imu_data(:,1) ./ 1e6;
times_gps = gps_data(:,1) ./ 1e6;

delta_t_gps = gps_data(2,1) - gps_data(1,1);
delta_t_gps = delta_t_gps / 1e6;

% new_ground_truth = zeros(size(times_imu,1),size(ground_truth_data,2));
% for i = 1:size(times_imu,1)
%     index = find(ground_truth_data == times_imu(i));
%     if ~isempty(index)
%         new_ground_truth(i,:) = ground_truth_data(index,:); 
%     end
% end

new_ground_truth = interp1(ground_truth_data(:, 1), ground_truth_data, times_imu, 'linear');

% ground_truth_data = new_ground_truth;

tf = new_ground_truth(end,1);
delta_t = new_ground_truth(2,1) - new_ground_truth(1,1);

% Data conversion
lat = new_ground_truth(:,2);
long = new_ground_truth(:,3);
alt = new_ground_truth(:,4);
[x,y,z] = latToX(lat, long, alt);

figure;
hold on;
plot3(lat,long,alt);

true_pos = [x,y,z];

lat = gps_data(:,3);
long = gps_data(:,4);
alt = gps_data(:,5);
[x,y,z] = latToX(lat, long, alt);
plot3(lat,long,alt);

gps_pos = [x,y,z];
gps_vel = gps_data(:,18:20);

gps_pos = gps_pos + normrnd(0, gnss_accuracy, [size(gps_pos,1), 3]);
gps_vel = gps_vel + normrnd(0, gnss_vel_acc, [size(gps_vel,1), 3]);

a = imu_data(:,7:9);
r = new_ground_truth(:,8);
p = new_ground_truth(:,9);
y = new_ground_truth(:,10);

[a1,a2,a3] = accToNED(a,r,p,y);

% Data conversion
lat = ground_truth_data(:,2);
long = ground_truth_data(:,3);
alt = ground_truth_data(:,4);
[x,y,z] = latToX(lat, long, alt);

true_pos_original = [x,y,z];




% figure;
% hold on;
% % plot3(true_pos_original(:,1), true_pos_original(:,2), true_pos_original(:,3));
% plot3(true_pos(:,1), true_pos(:,2), true_pos(:,3));
% plot3(gps_pos(:,1), gps_pos(:,2), gps_pos(:,3), '.');
% view(3);

u = [a1, a2, a3];

P0 = diag([gnss_accuracy^2, gnss_accuracy^2, 2^2, gnss_vel_acc^2, gnss_vel_acc^2, gnss_vel_acc^2]);
R = 0.0001.*P0;
% Q = diag([gnss_vel_acc^2, gnss_vel_acc^2, gnss_vel_acc^2, imu_acc^2, imu_acc^2, imu_acc^2]);
Q = diag([imu_acc^2, imu_acc^2, imu_acc^2, imu_acc^2, imu_acc^2, imu_acc^2]);

mu_hat = zeros(size(times_imu,1),6);
mu_hat(1,1:3) = true_pos(1,:);
mu_hat(1,4:6) = gps_vel(1,:);

P_hat = zeros(6,6,size(times_imu,1));
P_hat(:,:,1) = P0;


% Run EKF
gps_index = 1;
for i = 2:size(times_imu,1)

    if norm(u(i,:)) >= 4*9.81
        P = 0.000001 .* P0;
        % Q = 0.00000001.*diag([imu_acc^2, imu_acc^2, imu_acc^2, imu_acc^2, imu_acc^2, imu_acc^2]);
    else
        % Q = diag([imu_acc^2, imu_acc^2, imu_acc^2, imu_acc^2, imu_acc^2, imu_acc^2]);
        P = P0;
    end
    delta_t = times_imu(i) - times_imu(i-1);
    [mu_bar, P_bar] = ekf_predict(mu_hat(i-1,:), u(i,:), P_hat(:,:,i-1), Q, delta_t);
    
    if gps_index <= 47 && times_gps(gps_index) <= times_imu(i)
        sigma = 0.5*delta_t_gps^2*norm(u(i,:));
        gps_pos(gps_index,:) = gps_pos(gps_index,:) + normrnd(0,sigma,[1,3]);
        [mu_hat(i,:), P_hat(:,:,i)] = ekf_update(mu_bar, [gps_pos(gps_index,:), gps_vel(gps_index,:)], P_bar, R);
        gps_index = gps_index + 1;
    else
        mu_hat(i,:) = mu_bar;
        P_hat(:,:,i) = P_bar;
    end


end



% Plot real trajectory
figure;
hold on;
plot3(true_pos(:,1), true_pos(:,2), true_pos(:,3));
plot3(gps_pos(:,1), gps_pos(:,2), gps_pos(:,3), '.');
plot3(mu_hat(:,1), mu_hat(:,2), mu_hat(:,3), '.', 'Color', 'g');
view(3);
grid on;
xlabel('N [m]');
ylabel('E [m]');
zlabel('D [m]');
title('Plot from simulation data', 'FontSize',20);
legend('Ground truth', 'GPS data', 'Kalman filter estimation','FontSize',15);

figure;
subplot(3,1,1);
hold on;
plot(new_ground_truth(:,1),true_pos(:,1));
plot(times_gps, gps_pos(:,1), '.');
plot(times_imu, mu_hat(:,1));
xlabel('Time [s]');
ylabel('N [m]');
legend('Ground truth', 'GPS data', 'Kalman filter estimation');
title('N vs. time plot');
grid on;

subplot(3,1,2);
hold on;
plot(new_ground_truth(:,1),true_pos(:,2));
plot(times_gps, gps_pos(:,2), '.');
plot(times_imu, mu_hat(:,2));
xlabel('Time [s]');
ylabel('E [m]');
legend('Ground truth', 'GPS data', 'Kalman filter estimation');
title('E vs. time plot');
grid on;

subplot(3,1,3);
hold on;
plot(new_ground_truth(:,1),true_pos(:,3));
plot(times_gps, gps_pos(:,3), '.');
plot(times_imu, mu_hat(:,3));
xlabel('Time [s]');
ylabel('N [m]');
legend('Ground truth', 'GPS data', 'Kalman filter estimation');
title('D vs. time plot');
grid on;





% Error calculation
val = 0;
val2 = 0;
for i = 1:size(times_imu,1)
    val2 = val2 + sqrt( (true_pos(i,1) - mu_hat(i,1))^2 + (true_pos(i,2) - mu_hat(i,2))^2 + (true_pos(i,3) - mu_hat(i,3))^2 );
end

for i = 1:size(times_gps,1)
    index = find(new_ground_truth == times_gps(i));
    if ~isempty(index)
        val = val + sqrt( (true_pos(index,1) - gps_pos(i,1))^2 + (true_pos(index,2) - gps_pos(i,2))^2 + (true_pos(index,3) - gps_pos(i,3))^2 );
    end
end

fprintf('GPS mean error: %.2f\n', val/(size(times_gps,1)));
fprintf('Kalman mean error: %.2f\n', val2/(size(times_imu,1)));
fprintf('Error reduced by: %.2f%%\n', 100 * (val/(size(times_gps,1))) / (val2/(size(times_imu,1))));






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




function [n,e,d] = latToX(lat,long,alt)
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

    lat0 = lat(1);
    long0 = long(1);
    % alt0 = alt(1);

    
    n = -sin(lat0.*pi./180) .* cos(long0.*pi./180) .* x - sin(lat0.*pi./180) .* sin(long0.*pi./180) .* y + cos(lat0.*pi./180) .* z;
    e = -sin(long0.*pi./180) .* x + cos(long0.*pi./180) .* y;
    d = -cos(lat0.*pi./180) .* cos(long0.*pi./180) .* x - cos(lat0.*pi./180) .* sin(long0.*pi./180) .* y - sin(lat0.*pi./180) .* z;


end

function [a_n, a_e, a_d] = accToNED(a,r,p,y)
    a1 = a(:,1);
    a2 = a(:,2);
    a3 = a(:,3);

    a_n = cos(p.*pi./180) .* cos(y.*pi./180) .* a1 + ...
          (sin(r.*pi./180).*sin(p.*pi./180).*cos(y.*pi./180) - cos(r.*pi./180).*sin(y.*pi./180)) .* a2 + ...
          (cos(r.*pi./180).*sin(p.*pi./180).*cos(y.*pi./180) + sin(r.*pi./180).*sin(y.*pi./180)) .* a3;

    a_e = cos(p.*pi./180) .* sin(y.*pi./180) .* a1 + ...
          (sin(r.*pi./180).*sin(p.*pi./180).*sin(y.*pi./180) + cos(r.*pi./180).*cos(y.*pi./180)) .* a2 + ...
          (cos(r.*pi./180).*sin(p.*pi./180).*sin(y.*pi./180) - sin(r.*pi./180).*cos(y.*pi./180)) .* a3;

    a_d = -sin(p.*pi./180) .* a1 + sin(r.*pi./180).*cos(p.*pi./180) .* a2 + cos(r.*pi./180).*cos(p.*pi./180) .* a3 + 9.81;
end