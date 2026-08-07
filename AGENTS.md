# Generative-Burgers-KdV

仓库托管在 GitHub(Tongwu791/Generative-Burgers-KdV),开发在本目录(Windows)进行,
服务器通过 git pull 同步,目录对应关系:GitHub 仓库 Generative-Burgers-KdV ↔ 服务器 ~/ML/Kuramoto-Sivashisky-equation。

## 工作流

1. 在本目录修改代码;遵守 .gitignore(数据文件 *.mat、模型 *.pkl、缓存、日志不提交)。
2. 修改后运行验证(测试脚本/语法检查),然后:
   git add .
   git commit -m "说明改动"
   git push
3. 推送后在服务器上同步:
   ssh myserver "cd ~/ML/Kuramoto-Sivashisky-equation && git pull"
4. 需要跑训练/实验时在服务器上执行(wutong 账号下有 conda 环境)。

## 服务器信息

- 别名: myserver(10.181.9.80,用户 wutong,免密 SSH 已配置)
- 服务器项目路径: ~/ML/Kuramoto-Sivashisky-equation
- 大数据文件(.mat 等)只存在服务器上,不进仓库;本地需要数据时通过 scp/rsync 获取
