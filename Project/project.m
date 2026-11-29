
clc; clear; close all;


global nonlinear_error
global cross_axis_error
global gnss_accuracy

nonlinear_error = 0.0025 * 9.81;
cross_axis_error = 0.025 * 9.81; 
gnss_accuracy = 1.5;



% Run EKF








function [x_bar, P_bar] = ekf_predict(x_cur, u, P, Q, delta_t)
    F = eye(3);

    x_bar = dynamics_pred(x_cur, u, delta_t);
    P_bar = F * P * F' + Q;

end


function [x_hat, P_hat] = ekf_update(x_bar, x_gnss, P_bar, R)
    H = eye(3);

    dx = x_gnss - x_bar;

    K = P_bar * H' * inv(R + H * P_bar * H');  % Kalman gain

    x_hat = x_bar + K * dx;
    P_hat = (eye(3) - K * H) * P_bar;

end


% Predict based on dynamics
function x = dynamics_pred(x_cur, u, delta_t)
    v = u(1:3);
    a = u(4:6);

    x_no_noise = x_cur + 0.5 .* a .* delta_t^2 + v .* delta_t;

    sigma_a = nonlinear_error .* a ./ 3;
    noise = mvnrnd(zeros(1,3), sigma_a.^2);

    x = x_no_noise + 0.5 .* noise .* delta_t^2;
end



% Predict based on GNSS
function x = gnss_pred(x_cur, x_gnss)
    sigma_g = zeros(3,1);
    sigma_g(:,1) = gnss_accuracy;
    noise = mvnrnd(zeros(1,3), sigma_g.^2);

    x = x_cur + noise;
end


