# Scene 与 Session 数据接口

`api.py` 提供冻结场景与序列入口；Builder／DataSynth 的生产输入为统一归档根目录的 scene／sequence tar，序列通过相对路径和哈希绑定场景。`archive.py` 校验后临时展开，展开目录随读取对象释放，DataSynth CLI 在关闭仿真前显式清理。旧发布 tar 的兼容读取仍使用独立缓存。

`sources.py` 提供 `load_scene`、`load_session`、`BenchmarkSuite` 和旧发布包兼容入口；`frozen.py` 校验冻结契约并选择序列。资源清单列出场景资产、导航、初始状态、公开任务及私有 GT，所有文件按 SHA-256 验证。格式和调用示例见 [PUBLIC_API](../../docs/PUBLIC_API.md) 与 [SCENE_SESSION](../../docs/SCENE_SESSION.md)。
