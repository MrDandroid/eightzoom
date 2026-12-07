@echo off
chcp 65001 >nul
"E:\eightzoom\outputs\eightzoom-neural-runtime\Scripts\python.exe" -B -X utf8 "%~dp0evaluate_completion.py" --job "E:\eightzoom\releases\mixed-50-300bb-v6-fill\训练控制台\experiments\generated\zoom8-mixed-v6-desktop\run-1"
if errorlevel 1 (
  echo 评估未完成，请检查上方错误信息和完整的 1 亿次策略导出。
) else (
  echo 评估完成，请查看同目录下的 comparison.zh.txt。
)
pause
