clear; clc; close all;
load hw9.mat
warning ('off','all');

X = A * S + Noise;
X_no_noise = A * S;
figure
subplot(3, 1, 1)
plot(S(1, :))
hold on
plot(S(2, :))
plot(S(3, :))
title("sources")
hold off
subplot(3, 1, 2)
plot(X_no_noise(1, :))
hold on
plot(X_no_noise(2, :))
plot(X_no_noise(3, :))
title("Non-noisy Observations")
hold off
subplot(3, 1, 3)
plot(X(1, :))
hold on
plot(X(2, :))
plot(X(3, :))
rng(4)
title("Noisy Observations")
hold off
%% Part 1
B = randn(size(S, 1), size(X, 1));
B = B ./ vecnorm(B, 2, 2);
Y = B * X;
mu = 0.01;
con = [];
for iter = 1:1000
    g_f = -(inv(B)).' + sf_MSE_exp(Y, X);
    B = B - mu * g_f;
    B = B ./ vecnorm(B, 2, 2);
    Y = B * X;
    con = [con, norm(g_f) ^ 2];
end
disp("Method 1")
permutuation = B * A
S_hat = B * X;
S_hat = reorder(S_hat, S);
Error = norm(S_hat - S,'fro') ^ 2 / norm(S,'fro') ^ 2

plot_S(S, S_hat, "Method 1")
figure
plot(con)
xlabel('Iteration')
title("Convergence plot")
%% Part 2
B = randn(size(S, 1), size(X, 1));
B = B ./ vecnorm(B, 2, 2);
mu = 0.01;
[U,D] = eig(X * X.');
W = ((D ^ -0.5)*U');
Z = W * X;
Y = B * Z;
con = [];
for iter = 1:1000
    g_h = sf_MSE_exp(Y, Z);
    B_temp = zeros(3);
    for i = 1:3
        bi = B(i,:).' - mu * g_h(i,:).';
        bi = bi - B_temp(:,1:i-1) * (B_temp(:,1:i-1).' * bi);
        B_temp(:,i) = bi / norm(bi);
    end
    B = B_temp.';
    Y = B * Z;
    con = [con,  norm(g_h)^2];
end
disp("Method 2 - deflation ICA")
permutuation = B * W * A
S_hat = B * W * X;
S_hat = reorder(S_hat, S);
Error = norm(S_hat - S,'fro') ^ 2 / norm(S,'fro') ^ 2

plot_S(S, S_hat, "Method 2 - deflation ICA")

figure
plot(con)
xlabel('Iteration')
title("Convergence plot")
%% Part 3
B = randn(size(S, 1), size(X, 1));
B = B ./ vecnorm(B, 2, 2);
Y = B * X;
mu = 0.01;
con = [];
for iter = 1:1000
    g_f = -(inv(B)).' + sf_MSE_exp(Y, X);
    B = (eye(size(X, 1)) - mu * g_f * B.') * B;
    B = B ./ vecnorm(B, 2, 2);
    Y = B * X;
    con = [con, norm(g_f) ^ 2];
end
disp("Method 3 - equivariant ICA")
permutuation = B * A
S_hat = B * X;
S_hat = reorder(S_hat, S);
S_hat(1,:) = -S_hat(1,:) * vecnorm(S(1,:)) / vecnorm(S_hat(1,:));
S_hat(2,:) = -S_hat(2,:) * vecnorm(S(2,:)) / vecnorm(S_hat(2,:));
S_hat(3,:) = -S_hat(3,:) * vecnorm(S(3,:)) / vecnorm(S_hat(3,:));
Error = norm(S_hat - S,'fro') ^ 2 / norm(S,'fro') ^ 2

plot_S(S, S_hat, "Method 3 - equivariant ICA")

figure
plot(con)
xlabel('Iteration')
title("Convergence plot")
%%
function plot_S(S, S_hat, method_name)
    figure
    subplot(3, 1, 1)
    plot(S(1, :))
    hold on
    plot(S_hat(1, :))
    title(sprintf('S_1 with %s', method_name))
    hold off
    subplot(3, 1, 2)
    plot(S(2, :))
    hold on
    plot(S_hat(2, :))
    title(sprintf('S_2 with %s', method_name))
    hold off
    subplot(3, 1, 3)
    plot(S(3, :))
    hold on
    plot(S_hat(3, :))
    title(sprintf('S_3 with %s', method_name))
    hold off
end

function S_hat = reorder(S_hat, S)
    N = size(S_hat, 1);
    assignment = zeros(1, N);
    used = zeros(1, N);
    for i = 1:N
        corr = abs(S_hat(i, :) * S');
        [~, idx] = max(corr .* (~used));
        assignment(i) = idx;
        used(idx) = 1;
    end
    S_hat = S_hat(assignment, :);
    S_hat(1,:) = S_hat(1, :) * std(S(1, :)) / std(S_hat(1, :));
    S_hat(2,:) = -S_hat(2, :) * std(S(2, :)) / std(S_hat(2, :));
    S_hat(3,:) = S_hat(3, :) * std(S(3, :)) / std(S_hat(3, :));
end

function res = sf_MSE_exp(Y, X)
    N = size(X, 2);
    k = @(Y) [ones(1,N); Y; Y.^2; Y.^3; Y.^4; Y.^5];
    d_k = @(Y) [zeros(1,N); ones(1,N); 2*Y; 3*Y.^2; 4*Y.^3; 5*Y.^4];       
    res = [];    
    for i = 1:3
        ki = k(Y(i,:));
        dki = d_k(Y(i,:));
        theta_hat_i = pinv(ki * ki.' / N) * mean(dki, 2);
        score_fun = theta_hat_i.' * ki;
        res = [res; score_fun * X.'/ N];
    end
end
