def fix_label(df):
    """
    标签清洗函数：统一类别标签格式、去除异常标签
    :param df: 原始数据集DataFrame
    :return: 清洗标签后的DataFrame
    """
    # 去除首尾空格
    df["Class"] = df["Class"].str.strip()
    # 统一小写（可选，根据数据集需求）
    df["Class"] = df["Class"].str.lower()
    # 过滤空标签行
    df = df[df["Class"].notna()]
    df = df[df["Class"] != ""]
    return df