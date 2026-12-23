class Log:
    def __init__(self, project_name, task_name, args=None):
        if args is not None and not args.clearml:
            self.task = None
            self.logger = None
            return

        from clearml import Task, Logger

        self.task = Task.init(
            project_name=project_name,
            task_name=task_name,
            auto_connect_frameworks=False,
        )

        if args is not None:
            self.task.connect(vars(args))

        self.logger = Logger.current_logger()

    def scalar(self, title, series, value, step):
        if self.logger is not None:
            self.logger.report_scalar(title, series, value, step)
