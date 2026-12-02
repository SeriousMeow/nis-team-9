from simulator.schedule import Schedule

from .models import ScheduleStats


def collect_stats(schedule: Schedule) -> ScheduleStats:
    return ScheduleStats(
        gpu_count=schedule.gpu_count,
        channel_count=schedule.channel_count,
        threadblock_count=sum(len(gpu.blocks) for gpu in schedule.gpus),
    )
