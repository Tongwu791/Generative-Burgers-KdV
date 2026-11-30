function [u_sol, tspan] = Burgers_KdV(u_initial, eps, delta, T, L, N_grid, DT, N_out)
%BURGERS_KdV  求解 u_t + u*u_x - eps*u_xx + delta*u_xxx = 0（周期边界，区间 [0,L]）
%   [u_sol, tspan] = Burgers_KdV(u_initial, eps, delta, T, L, N_grid, DT, N_out)
%
%   输入:
%     u_initial : 初值，长度为 N_out 的行向量（在输出 x 网格上采样）
%     eps       : 扩散系数  (>=0)，方程中为 -eps*u_xx
%     delta     : 色散系数  (>=0)，方程中为 +delta*u_xxx
%     T         : 终止时间
%     L         : 区间长度（默认 1）
%     N_grid    : 谱分辨率（建议 2 的幂，默认 256）
%     DT        : 时间步长（默认 2e-5）
%     N_out     : 输出网格点数（默认 101）
%
%   输出:
%     u_sol : N_out x N_out 矩阵，u_sol(j,:) = u(x, t_j)
%     tspan : N_out x 1 的时间网格
%
%   数值方法: 傅里叶伪谱 + IF-RK4（积分因子四阶龙格-库塔），2/3 去混淆。
%   与 Python 参考求解器(gen_ed_refs.py / gen_ed_train.py)一致。

% ---------------- 默认参数 ----------------
if nargin < 5 || isempty(L),       L       = 1;     end
if nargin < 6 || isempty(N_grid),  N_grid  = 256;   end
if nargin < 7 || isempty(DT),      DT      = 2e-5;  end
if nargin < 8 || isempty(N_out),   N_out   = 101;   end

u_initial = u_initial(:)';

% ---------------- 网格与波数 ----------------
x_inc  = linspace(0, L, N_out);                  % 输出 x 网格（含两端点）
x_solv = linspace(0, L, N_grid+1); x_solv = x_solv(1:end-1); % 周期网格：N_grid 个点，不含右端点
k      = (2*pi/L) * [0:N_grid/2-1, -N_grid/2:-1]';          % 波数

% ---------------- 初值插值到谱网格 ----------------
u0 = interp1(x_inc, u_initial, x_solv, 'linear');
uh = fft(u0(:));

% ---------------- 线性算子与积分因子 ----------------
Lop = -eps*k.^2 + 1i*delta*k.^3;    % 对应 u_t+uu_x-eps*u_xx+delta*u_xxx=0
E   = exp(Lop*DT);
Eh  = exp(Lop*DT/2);

% 2/3 去混淆：只保留 |k| < (N_grid/3) 的模式
Nk = floor(N_grid/3);

% ---------------- 时间推进 ----------------
tspan = linspace(0, T, N_out)';
u_sol = zeros(N_out, N_out);
u_sol(1, :) = u_initial;            % t=0 时刻即初值本身

ti  = 0;
nxt = 2;
step = 0;
while ti <= T + 1e-10
    % 在目标时刻保存剖面（线性插值到输出网格）
    if nxt <= N_out && ti >= tspan(nxt) - DT/2
        uq = interp1(x_solv, real(ifft(uh)), x_inc, 'linear', 'extrap');
        uq(end) = uq(1);            % 周期闭合
        u_sol(nxt, :) = uq;
        nxt = nxt + 1;
    end

    % IF-RK4 步
    k1 = nlfun(uh, k, Nk, N_grid);
    k2 = nlfun(uh + 0.5*DT*k1, k, Nk, N_grid);
    k3 = nlfun(uh + 0.5*DT*k2, k, Nk, N_grid);
    k4 = nlfun(E.*uh + DT*Eh.*k3, k, Nk, N_grid);
    uh = E.*uh + (DT/6).*(E.*k1 + 2*Eh.*(k2+k3) + k4);

    ti = ti + DT;
    step = step + 1;

    % 数值稳定性检查（便于调试）
    if mod(step, 5000) == 0 && ~all(isfinite(uh))
        warning('Burgers_KdV:NonFinite', ...
            '检测到非有限值，t=%.4f 处中止。请减小 DT 或增大 N_grid。', ti);
        break;
    end
end

% 兜底：确保最后一个输出时刻已保存
if nxt <= N_out
    u_sol(nxt:end, :) = repmat(u_sol(nxt-1, :), N_out-nxt+1, 1);
end
end

% ---------------- 非线性项（2/3 去混淆） ----------------
function out = nlfun(v, k, Nk, N)
vc = v;
vc(Nk+1:N-Nk) = 0;                  % 去混淆掩码
u  = real(ifft(vc));
out = -0.5i*k.*fft(u.^2);           % -u*u_x 的谱形式
end
