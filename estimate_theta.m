%% estimate_theta.m
% 逐月估计每日市场情绪 theta
%
% 逻辑：
%   对 d = 1, 2, ..., N-1（估计第 d 期情绪）：
%   - 调用 GMM 结果中 d+1 期的参数 (theta_bar, zeta_theta, sigma_theta, sigma_Y, mu_Y)
%   - 使用第 d 期真实 SPX 收盘价，由 GBM 方程反解布朗运动增量 Δω_i
%   - 将 Δω_i → Z_i = Δω_i / sqrt(dt)，代入 OU 递推计算每日 theta_i
%   - theta_0 的初始值：第 1 期取 theta_bar；后续各期取上一期 theta 的均值
%   - 保存每日 theta 序列及月度均值

clear; clc;
tic;

%% ── 1. 载入数据 ───────────────────────────────────────────────────────────
load('pw.mat');                               % options, spx, t_1, t_2, t_3
gmm = readmatrix('GMM_Optimization_Results_V2.csv');

% CSV 列序（第1行为表头，readmatrix 自动跳过）：
%  1:d  2:gamma0_init  3:nu0_init  4:theta_bar_init  5:zeta_theta_init
%  6:sigma_theta_init  7:gamma0_opt  8:nu0_opt  9:theta_bar_opt
%  10:zeta_theta_opt  11:sigma_theta_opt  12:fval  13:sigma_Y  14:mu_Y  15:steps
COL_D           = 1;
COL_THETA_BAR   = 9;
COL_ZETA_THETA  = 10;
COL_SIGMA_THETA = 11;
COL_SIGMA_Y     = 13;
COL_MU_Y        = 14;

% 建立 d → gmm行 的映射，方便查找
d_list = gmm(:, COL_D);          % 所有已估计月份的 d 值
dt = 1 / 252;                    % 日时间步长

N = 244;                          % 总月数

%% ── 2. 预分配存储 ─────────────────────────────────────────────────────────
theta_series_all = cell(N, 1);    % 每期的日度 theta 序列（cell，长度不等）
theta_avg_all    = NaN(N, 1);     % 每期的 theta 均值
date_series_all  = cell(N, 1);    % 每期对应的日期向量

%% ── 3. 主循环：逐期估计 ───────────────────────────────────────────────────
prev_theta_avg = NaN;   % 上一期的 theta 均值（滚动传递）

for d = 1 : N-1
    % ── 3.1 检查 t_1 索引合法性 ──────────────────────────────────────────
    if isnan(t_1(d)) || isnan(t_1(d+1))
        fprintf('d = %3d: t_1 索引 NaN，跳过。\n', d);
        continue;
    end

    % ── 3.2 读取 d+1 期的 GMM 参数 ───────────────────────────────────────
    idx_next = find(d_list == d+1, 1);
    if isempty(idx_next)
        fprintf('d = %3d: GMM 结果中找不到 d+1=%d，跳过。\n', d, d+1);
        continue;
    end
    theta_bar   = gmm(idx_next, COL_THETA_BAR);
    zeta_theta  = gmm(idx_next, COL_ZETA_THETA);
    sigma_theta = gmm(idx_next, COL_SIGMA_THETA);
    sigma_Y     = gmm(idx_next, COL_SIGMA_Y);
    mu_Y        = gmm(idx_next, COL_MU_Y);

    % ── 3.3 提取第 d 期真实 SPX 价格 ─────────────────────────────────────
    % 第 d 期的日期区间：[options(t_1(d),1),  options(t_1(d+1),1) )
    date_start_d = options(t_1(d),   1);
    date_end_d   = options(t_1(d+1), 1);

    j_start = find(spx(:,1) >= date_start_d, 1, 'first');
    j_end   = find(spx(:,1) <  date_end_d,   1, 'last');

    if isempty(j_start) || isempty(j_end) || j_start >= j_end
        fprintf('d = %3d: 无有效 SPX 价格数据，跳过。\n', d);
        continue;
    end

    prices = spx(j_start : j_end, 2);   % [n_day+1 × 1] 当期收盘价（含首日）
    dates  = spx(j_start+1 : j_end, 1); % 对应 theta_1..theta_{n_day} 的日期
    n_day  = length(prices) - 1;         % 有效天数（产生 n_day 个增量）

    if n_day < 1
        fprintf('d = %3d: 价格序列过短（%d 天），跳过。\n', d, n_day);
        continue;
    end

    % ── 3.4 由 GBM 方程反解布朗运动增量 Δω_i ────────────────────────────
    % GBM:  log(Y_{i+1}/Y_i) = (mu_Y - 0.5*sigma_Y^2)*dt + sigma_Y*domega_i
    % =>    domega_i = [log(Y_{i+1}/Y_i) - drift*dt] / sigma_Y
    log_ret = log(prices(2:end) ./ prices(1:end-1));   % [n_day × 1]
    drift   = (mu_Y - 0.5 * sigma_Y^2) * dt;
    domega  = (log_ret - drift) / sigma_Y;             % [n_day × 1]
    Z       = domega / sqrt(dt);                       % 对应标准正态冲击

    % ── 3.5 OU 递推估计情绪 theta ─────────────────────────────────────────
    % theta_{i+1} = theta_bar + (theta_i - theta_bar)*a + coef*Z_{i+1}
    % theta_0    : 第 1 期取 theta_bar，后续取上期均值
    a    = exp(-zeta_theta * dt);
    coef = sigma_theta * sqrt((1 - exp(-2*zeta_theta*dt)) / (2*zeta_theta));

    if d == 1 || isnan(prev_theta_avg)
        theta_0 = theta_bar;
    else
        theta_0 = prev_theta_avg;
    end

    % 递推（Z(i) 驱动 theta(i+1)，因此 theta 序列有 n_day+1 个点：0..n_day）
    theta = zeros(n_day + 1, 1);
    theta(1) = theta_0;
    for i = 1 : n_day
        theta(i+1) = theta_bar + (theta(i) - theta_bar) * a + coef * Z(i);
    end

    % 保存 theta_1 .. theta_{n_day}（即 theta(2:end)，对应每个交易日）
    theta_daily = theta(2:end);   % [n_day × 1]
    theta_avg   = mean(theta_daily);

    theta_series_all{d} = theta_daily;
    date_series_all{d}  = dates;
    theta_avg_all(d)     = theta_avg;
    prev_theta_avg       = theta_avg;

    fprintf('d = %3d: n_day = %2d, theta_0 = %7.4f, theta_avg = %7.4f\n', ...
            d, n_day, theta_0, theta_avg);
end

toc;

%% ── 4. 整理并保存日度结果 ────────────────────────────────────────────────
% 输出1：日度宽表  theta_daily_estimates.csv
% 列：d, date(Excel数值), theta
rows_daily = [];
for d = 1 : N-1
    if isempty(theta_series_all{d}), continue; end
    series = theta_series_all{d};
    dates_d = date_series_all{d};
    n = length(series);
    rows_daily = [rows_daily; ...
                  repmat(d, n, 1), dates_d(:), series(:)];   %#ok<AGROW>
end

tbl_daily = array2table(rows_daily, 'VariableNames', {'d', 'date_num', 'theta'});
writetable(tbl_daily, 'theta_daily_estimates.csv');
fprintf('\n✅ 日度 theta 已保存至 theta_daily_estimates.csv  (行数: %d)\n', height(tbl_daily));

%% ── 5. 整理并保存月度均值 ────────────────────────────────────────────────
% 输出2：月度宽表  theta_monthly_averages.csv
% 列：d, theta_average
rows_monthly = [(1:N)', theta_avg_all];
tbl_monthly  = array2table(rows_monthly, 'VariableNames', {'d', 'theta_average'});
writetable(tbl_monthly, 'theta_monthly_averages.csv');
fprintf('✅ 月度均值已保存至 theta_monthly_averages.csv\n');

%% ── 6. 快速可视化 ────────────────────────────────────────────────────────
valid_d   = find(~isnan(theta_avg_all));
start_dt  = datetime(1996, 1, 2);
dates_plt = start_dt + calmonths(valid_d - 1);

figure('Name', 'Monthly Average Theta', 'Color', 'w', 'Position', [100 100 1100 400]);
plot(dates_plt, theta_avg_all(valid_d), '.-', 'LineWidth', 1.4, 'MarkerSize', 8);
yline(0, '--k', 'Alpha', 0.4);
xlabel('Date'); ylabel('\theta_{avg}');
title('Estimated Monthly Average Sentiment (\theta) — 1996 to 2016');
grid on; box on; xtickformat('yyyy-MM');
