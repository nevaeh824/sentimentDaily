%% plot_daily_theta_vs_spx.m
% 日度 theta 与 SPX 每日收盘价折线对比（双 Y 轴）
% 依赖：pw.mat, theta_daily_estimates.csv
% 注意：pw.mat 日期列为 Excel 序列日期，需用 'ConvertFrom','excel' 转换

clear; clc;

%% 1. 载入日度 theta（列：d, date_num, theta）
theta_tbl  = readmatrix('theta_daily_estimates_V1.csv');
% date_num 列是从 pw.mat 直接取出的 Excel 序列日期
theta_dnum_excel = theta_tbl(:, 2);
theta_vals       = theta_tbl(:, 3);

% Excel 序列日期 → MATLAB datenum（用于 datestr / datetick）
theta_dnum = datenum(datetime(theta_dnum_excel, 'ConvertFrom', 'excel'));

%% 2. 载入 SPX 日度收盘价
load('pw.mat');
spx_dnum_excel = spx(:, 1);   % Excel 序列日期
spx_price      = spx(:, 2);

% 同样转换
spx_dnum = datenum(datetime(spx_dnum_excel, 'ConvertFrom', 'excel'));

% 截取与 theta 相同的时间范围
t_min = min(theta_dnum);
t_max = max(theta_dnum);
mask  = spx_dnum >= t_min & spx_dnum <= t_max;
spx_dnum  = spx_dnum(mask);
spx_price = spx_price(mask);

% 打印确认
fprintf('SPX  范围: %s  ~  %s\n', datestr(spx_dnum(1),'yyyy-mm-dd'), datestr(spx_dnum(end),'yyyy-mm-dd'));
fprintf('Theta范围: %s  ~  %s\n', datestr(theta_dnum(1),'yyyy-mm-dd'), datestr(theta_dnum(end),'yyyy-mm-dd'));

%% 3. 绘图（双 Y 轴）
figure('Name', 'Daily Theta vs SPX', 'Color', 'w', 'Position', [80 80 1300 500]);

yyaxis left
plot(spx_dnum, spx_price, 'Color', [0.18 0.44 0.72], 'LineWidth', 1.2);
ylabel('SPX 收盘价', 'FontSize', 11);

yyaxis right
plot(theta_dnum, theta_vals, 'Color', [0.85 0.20 0.10], 'LineWidth', 0.9);
yline(0, '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 0.8);
ylabel('日度情绪 \theta', 'FontSize', 11);

xlabel('日期', 'FontSize', 11);
title('日度市场情绪 \theta  vs  SPX 每日收盘价（1996–2016）', 'FontSize', 13, 'FontWeight', 'bold');
legend({'SPX 收盘价', '日度 \theta'}, 'Location', 'northwest', 'FontSize', 9);
grid on; box on;
datetick('x', 'yyyy', 'keeplimits');
set(gca, 'XTickLabelRotation', 30);
