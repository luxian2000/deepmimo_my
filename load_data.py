import deepmimo as dm

# 定义搜索条件
query = {
    'bands': ['mmW'],          # 频段: sub6, mmW, subTHz
    'environment': 'outdoor',   # 环境: indoor, outdoor
    # 'city': 'Boston'          # 可选，按城市名筛选
    # 'numRx': {'min': 10000}    # 可选，按接收机数量筛选
}

# 执行搜索，返回匹配的场景名称列表
matching_scenarios = dm.search(query)
print(matching_scenarios)

# 下载场景
scenario_name = 'city_0_newyork_28' # 替换为你想下载的场景名
download_path = dm.download(scenario_name)
print(f"场景已下载到: {download_path}")