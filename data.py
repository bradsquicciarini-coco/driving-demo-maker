import os
from datetime import datetime
from typing import List

from foxglove_data_platform.client import Client, OutputFormat


def download_data(
    output_file: str,
    device_name: str,
    start: datetime,
    end: datetime,
    topics: List[str],
    overwrite: bool = False,
):
    """Download trip data from Foxglove API and save to disk"""

    dir_path = os.path.dirname(output_file)
    if not os.path.exists(dir_path):
        logger.debug(f"Creating directory: {dir_path}")
        os.makedirs(dir_path)

    if os.path.exists(output_file) and not overwrite:
        logger.debug(f"File {output_file} already exists. Skipping download")
        return

    client = Client(token=os.environ["FOXGLOVE_API_TOKEN"])
    data = client.download_data(
        device_name=device_name,
        start=start,
        end=end,
        topics=topics,
        output_format=OutputFormat.mcap0,
    )
    print(f"Writing to {output_file}")
    with open(output_file, "wb") as f:
        f.write(data)
