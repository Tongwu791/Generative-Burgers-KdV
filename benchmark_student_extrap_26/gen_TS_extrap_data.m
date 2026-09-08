function gen_TS_extrap_data(varargin)
%GEN_TS_EXTRAP_DATA  生成 teacher-student 时域外推数据集
%   输出 TS_extrap_data.mat，仅包含 4 个变量:
%     u_train  : (N, 101, 101)  t in [0,0.5]（teacher 训练域，短时）
%     u_test   : (Nt, 101, 101) t in [0,1]  （student 评估域，全时）
%     fea_train: (N, 2)  [eps, delta]
%     fea_test : (Nt, 2) [eps, delta]
%   初值取自 Burger.mat 的 input；9 种 (eps,delta) 组合。
%
%   用法: gen_TS_extrap_data('n_train_per_combo', 50, 'n_test_per_combo', 10)

p = inputParser;
addParameter(p, 'eps_list',     [0.01 0.02 0.03]);
addParameter(p, 'delta_list',   [1e-4 4e-4 9e-4]);
addParameter(p, 'n_train_per_combo', 500);
addParameter(p, 'n_test_per_combo',  100);
addParameter(p, 'train_start', 1);              % Burger.mat 训练初值起始行
addParameter(p, 'test_start',  1001);           % 测试初值起始行
addParameter(p, 'N_grid',      256);
addParameter(p, 'DT',          5e-5);
addParameter(p, 'N_out',       101);
addParameter(p, 'outfile',     'TS_extrap_data_robust.mat');
addParameter(p, 'n_workers',   6);
parse(p, varargin{:});

eps_list = p.Results.eps_list;
delta_list = p.Results.delta_list;
n_tr = p.Results.n_train_per_combo;
n_te = p.Results.n_test_per_combo;
N_grid = p.Results.N_grid; DT = p.Results.DT; N_out = p.Results.N_out;

S = load('Burger.mat', 'input');
ics = S.input;                                   % 1200 x 101

combos = zeros(numel(eps_list)*numel(delta_list), 2);
ci = 0;
for e = eps_list
    for d = delta_list
        ci = ci + 1; combos(ci, :) = [e, d];
    end
end

n_tr_total = size(combos,1)*n_tr; n_te_total = size(combos,1)*n_te;
sol = cell(n_tr_total + n_te_total, 1);
parpool('local', p.Results.n_workers);
parfor k = 1:(n_tr_total + n_te_total)
    if k <= n_tr_total
        c = ceil(k/n_tr); i = k - (c-1)*n_tr;
        u_sol = Burgers_KdV(ics(p.Results.train_start+i-1, :), combos(c,1), combos(c,2), ...
                            0.5, 1, N_grid, DT, N_out);
        sol{k} = u_sol';                          % (x, t)
    else
        kk = k - n_tr_total; c = ceil(kk/n_te); i = kk - (c-1)*n_te;
        u_sol = Burgers_KdV(ics(p.Results.test_start+i-1, :), combos(c,1), combos(c,2), ...
                            1.0, 1, N_grid, DT, N_out);
        sol{k} = u_sol';
    end
end
delete(gcp('nocreate'));

u_train = zeros(N_out, N_out, n_tr_total); u_test = zeros(N_out, N_out, n_te_total);
fea_train = zeros(n_tr_total, 2); fea_test = zeros(n_te_total, 2);
for c = 1:size(combos,1)
    for i = 1:n_tr
        u_train(:, :, (c-1)*n_tr + i) = sol{(c-1)*n_tr + i};
        fea_train((c-1)*n_tr + i, :) = combos(c, :);
    end
    for i = 1:n_te
        u_test(:, :, (c-1)*n_te + i) = sol{n_tr_total + (c-1)*n_te + i};
        fea_test((c-1)*n_te + i, :) = combos(c, :);
    end
    fprintf('combo eps=%.3g delta=%.3g assembled\n', combos(c,1), combos(c,2));
end

% 转成 (N, t, x) 布局（与 Python/scipy 读取一致）
u_train = permute(u_train, [3 2 1]);
u_test  = permute(u_test,  [3 2 1]);
save(p.Results.outfile, 'u_train', 'u_test', 'fea_train', 'fea_test');
fprintf('saved %s: u_train %s, u_test %s\n', p.Results.outfile, ...
    mat2str(size(u_train)), mat2str(size(u_test)));
end
