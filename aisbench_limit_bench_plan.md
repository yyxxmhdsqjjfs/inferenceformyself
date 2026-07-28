# TTFT/TPOT 约束下自动逼近并发/QPS 极限测试脚本 — 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 创建一个自动化测试脚本，在用户指定的 TTFT 和/或 TPOT 约束下，通过二分搜索自动逼近推理服务的并发极限或 QPS 极限。

**Architecture:** 脚本复用 `aisbench_auto_tools_prefix/` 中已有的数据集生成、API 配置修改、结果解析等模块，新增二分搜索调度器作为核心控制器。支持两种搜索模式：(a) request_rate=0 时二分搜索 concurrency 找并发极限；(b) 二分搜索 request_rate（concurrency 设为足够高）找 QPS 极限。每次测试前执行 3 轮 warmup，数据集条数始终为 concurrency × 4。

**Tech Stack:** Python 3.10+, ais_bench_benchmark, pandas, transformers (tokenizer)

---

## 文件结构

```
aisbench_auto_tools_prefix/
├── limit_bench.py          # [新建] 主脚本：参数解析 + 二分搜索调度 + 结果报告
├── config.py               # [已有] 复用，不修改
├── default_api.py          # [已有] 复用，不修改
├── generate_dataset.py     # [已有] 复用，不修改
├── save_file.py            # [已有] 复用，不修改
├── data_picker.py          # [已有] 复用，不修改
├── cal_prefix_hit_rate.py  # [已有] 复用，不修改
├── GSM8K.jsonl             # [已有] 源数据
└── limit_bench_result.csv  # [运行时生成] 二分搜索过程记录
```

只需新建 **1 个文件**：`limit_bench.py`，其余全部复用。

---

## 算法设计

### 模式 A：固定 request_rate=0，二分搜索 concurrency

```
输入: ttft_limit, tpot_limit, concurrency_range=[lo, hi]
输出: 满足约束的最大 concurrency

while lo <= hi:
    mid = (lo + hi) // 2
    data_num = mid * 4                          # 数据集条数 = 并发数 × 4
    生成数据集(data_num 条)
    修改 API 配置(concurrency=mid, request_rate=0)
    warmup 3 次（执行 aisbench 命令，丢弃结果）
    正式测试 1 次（执行 aisbench 命令，解析日志）
    提取 TTFT_avg, TPOT_avg
    if (TTFT_avg <= ttft_limit) AND (TPOT_avg <= tpot_limit):
        best = mid                              # 记录当前最优
        lo = mid + 1                            # 尝试更高并发
    else:
        hi = mid - 1                            # 降低并发

return best
```

### 模式 B：二分搜索 request_rate，concurrency 设为足够高

```
输入: ttft_limit, tpot_limit, concurrency(固定高值), request_rate_range=[lo, hi]
输出: 满足约束的最大 request_rate 及对应 QPS

data_num = concurrency * 4                      # 一次性生成足够大的数据集
生成数据集(data_num 条)
修改 API 配置(concurrency=固定值)

while (hi - lo) > tolerance:
    mid = (lo + hi) / 2
    修改 request_rate = mid
    warmup 3 次
    正式测试 1 次
    提取 TTFT_avg, TPOT_avg, QPS
    if (TTFT_avg <= ttft_limit) AND (TPOT_avg <= tpot_limit):
        best_rate = mid
        best_qps = QPS
        lo = mid + step                         # 尝试更高请求率
    else:
        hi = mid - step                         # 降低请求率

return best_rate, best_qps
```

### 约束判定逻辑

```python
def check_constraints(ttft_avg, tpot_avg, ttft_limit, tpot_limit):
    """任一 limit 为 None 表示不限制该指标"""
    if ttft_limit is not None and ttft_avg > ttft_limit:
        return False
    if tpot_limit is not None and tpot_avg > tpot_limit:
        return False
    return True
```

---

## Task 1: 脚本骨架与参数解析

**Files:**
- Create: `aisbench_auto_tools_prefix/limit_bench.py`

- [ ] **Step 1: 创建脚本骨架，包含 sys.path 设置、imports 和参数解析**

```python
#!/usr/bin/env python3
"""
limit_bench.py — 在 TTFT/TPOT 约束下自动逼近并发或 QPS 极限

使用方式:
  # 模式A: request_rate=0, 二分搜索 concurrency
  python3 limit_bench.py --mode concurrency \
      --input_len 2048 --output_len 512 \
      --ttft_limit 200 --tpot_limit 50

  # 模式B: 二分搜索 request_rate, concurrency 固定
  python3 limit_bench.py --mode request_rate \
      --input_len 2048 --output_len 512 \
      --ttft_limit 200 --concurrency 512

  # 只限制 TTFT
  python3 limit_bench.py --mode concurrency \
      --input_len 2048 --output_len 512 \
      --ttft_limit 200
"""

import os
import sys
import argparse
import logging
import re
import time
import traceback
from datetime import datetime

# 将脚本所在目录加入 sys.path，确保能导入同目录下的模块
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from config import (
    DATASET_PATH, WORK_PATH, MODEL_NAME, MODEL_PATH,
    HOST_IP, HOST_PORT, API_KEY, DEFAULT_PERFORMANCE_TEST, OUTPUT_DIR
)
from generate_dataset import create_multi_prefix_dataset

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="在 TTFT/TPOT 约束下自动逼近并发或 QPS 极限"
    )
    # 搜索模式
    parser.add_argument(
        '--mode', type=str, required=True,
        choices=['concurrency', 'request_rate'],
        help="搜索模式: concurrency=固定rr为0搜索并发极限, request_rate=固定并发搜索QPS极限"
    )

    # 约束条件（至少填一个）
    parser.add_argument('--ttft_limit', type=float, default=None,
                        help="TTFT 上限 (ms)，不填则不限制")
    parser.add_argument('--tpot_limit', type=float, default=None,
                        help="TPOT 上限 (ms)，不填则不限制")

    # 数据集参数
    parser.add_argument('--input_len', type=int, default=2048,
                        help="输入 token 长度 (default: 2048)")
    parser.add_argument('--output_len', type=int, default=512,
                        help="输出 token 长度 (default: 512)")

    # 搜索范围
    parser.add_argument('--min_concurrency', type=int, default=1,
                        help="并发搜索下界 (default: 1)")
    parser.add_argument('--max_concurrency', type=int, default=2048,
                        help="并发搜索上界 (default: 2048)")
    parser.add_argument('--min_request_rate', type=float, default=0.5,
                        help="请求率搜索下界 (default: 0.5)")
    parser.add_argument('--max_request_rate', type=float, default=200.0,
                        help="请求率搜索上界 (default: 200.0)")
    parser.add_argument('--request_rate_tolerance', type=float, default=0.5,
                        help="请求率搜索精度 (default: 0.5)")

    # 模式B专用参数
    parser.add_argument('--concurrency', type=int, default=2048,
                        help="模式B中固定的并发数 (default: 2048)")

    # Warmup 配置
    parser.add_argument('--warmup_rounds', type=int, default=3,
                        help="每轮测试前的 warmup 次数 (default: 3)")

    # 测试类型
    parser.add_argument('--test_type', type=str, default='stream',
                        choices=['stream', 'text'],
                        help="流式或非流式 (default: stream)")

    # 其他
    parser.add_argument('--npu_num', type=int, default=1,
                        help="NPU 卡数，用于单卡吞吐计算 (default: 1)")
    parser.add_argument('--enable_think', action='store_true', default=False,
                        help="启用思考模式 (DS V3.1)")
    parser.add_argument('--dataset', type=str, default='none',
                        help="指定已有数据集路径（跳过自动生成）")

    args = parser.parse_args()

    # 校验：至少需要一个约束
    if args.ttft_limit is None and args.tpot_limit is None:
        parser.error("至少需要指定 --ttft_limit 或 --tpot_limit 中的一个")

    return args
```

- [ ] **Step 2: 验证脚本可以正常解析参数**

Run: `cd aisbench_auto_tools_prefix && python3 limit_bench.py --help`
Expected: 打印帮助信息，包含所有参数说明

- [ ] **Step 3: 验证缺少约束时报错**

Run: `python3 limit_bench.py --mode concurrency --input_len 2048 --output_len 512`
Expected: 报错 "至少需要指定 --ttft_limit 或 --tpot_limit 中的一个"

- [ ] **Step 4: Commit**

```bash
git add aisbench_auto_tools_prefix/limit_bench.py
git commit -m "feat: add limit_bench.py skeleton with argument parsing"
```

---

## Task 2: 数据集准备与 API 配置修改

**Files:**
- Modify: `aisbench_auto_tools_prefix/limit_bench.py`

- [ ] **Step 1: 实现 prepare_dataset 函数**

在 `limit_bench.py` 中 `parse_arguments` 函数之后添加：

```python
def symlink_force(target, link_name):
    """创建符号链接，如果已存在则先删除"""
    try:
        os.symlink(target, link_name)
    except OSError as e:
        import errno
        if e.errno == errno.EEXIST:
            os.remove(link_name)
            os.symlink(target, link_name)
        else:
            raise e


def prepare_dataset(concurrency, input_len, model_path, dataset_path,
                    custom_dataset=None):
    """
    准备测试数据集。data_num = concurrency * 4。
    如果指定了 custom_dataset，则直接使用（但会校验条数）。
    返回数据集文件路径。
    """
    data_num = concurrency * 4

    if custom_dataset and custom_dataset != 'none':
        if not os.path.exists(custom_dataset):
            logger.error(f"指定的数据集 {custom_dataset} 不存在")
            sys.exit(1)
        logger.info(f"使用指定数据集: {custom_dataset}")
        return custom_dataset

    if not os.path.exists(dataset_path):
        logger.error(f"数据集工作目录 {dataset_path} 不存在，请先创建")
        sys.exit(1)

    base_name = os.path.basename(os.path.normpath(model_path))
    dataset_name = f"GSM8K-in{input_len}-num{data_num}-{base_name}.jsonl"
    dataset_jsonl_path = os.path.join(dataset_path, dataset_name)

    if not os.path.exists(dataset_jsonl_path):
        logger.info(f"数据集 {dataset_name} 不存在，开始生成 ({data_num} 条)...")
        _, dataset_jsonl_path = create_multi_prefix_dataset(
            model_path, input_len, data_num, dataset_path,
            0, 1, 0, 1, 1,  # prefix_flag=0, dp=1, repeat_rate=0, seed=1, prefix_num=1
            None, None, None, None  # 不使用变长
        )
        logger.info(f"数据集已生成: {dataset_jsonl_path}")
    else:
        logger.info(f"数据集已存在: {dataset_jsonl_path}")

    return dataset_jsonl_path


def setup_dataset_symlink(src_file, work_path):
    """将数据集软链接到 aisbench 的 gsm8k 目录下"""
    dst_dir = os.path.join(work_path, "ais_bench/datasets/gsm8k")
    if not os.path.exists(dst_dir):
        os.makedirs(dst_dir, exist_ok=True)

    # 确保 train.jsonl 存在（aisbench 需要）
    train_dataset = os.path.join(dst_dir, "train.jsonl")
    if not os.path.exists(train_dataset):
        open(train_dataset, 'w').close()

    dst_file = os.path.join(dst_dir, "test.jsonl")
    symlink_force(src_file, dst_file)
    logger.info(f"数据集软链接已创建: {dst_file} -> {src_file}")
```

- [ ] **Step 2: 实现 modify_api_config 函数**

在 `prepare_dataset` 和 `setup_dataset_symlink` 之后添加：

```python
def modify_api_config(concurrency, request_rate, output_len, test_type,
                      enable_think):
    """
    基于 default_api.py 模板生成实际的 API 配置文件，
    并软链接到 aisbench 的配置目录。
    """
    # 确定模型类型和缩写
    if test_type == "text":
        api_test_type = "VLLMCustomAPIChat"
        api_test_abbr = "vllm-api-general-chat"
    else:
        api_test_type = "VLLMCustomAPIChatStream"
        api_test_abbr = "vllm-api-stream-chat"

    # 构建 generation_kwargs
    generation_kwargs = "temperature=0,\n\t\t\tignore_eos=True"
    if enable_think:
        generation_kwargs += ',\n\t\t\tchat_template_kwargs={"enable_thinking": True}'

    # 读取模板并替换占位符
    template_path = os.path.join(SCRIPT_DIR, "default_api.py")
    with open(template_path, 'r') as f:
        template_content = f.read()

    config_content = template_content
    config_content = config_content.replace("test_type_for_replace", api_test_type)
    config_content = config_content.replace("test_abbr_for_replace", api_test_abbr)
    config_content = config_content.replace("model_path_for_replace", MODEL_PATH)
    config_content = config_content.replace("model_name_for_replace", MODEL_NAME)
    config_content = config_content.replace("api_key_for_replace", API_KEY)
    config_content = config_content.replace("rr_for_replace", str(request_rate))
    config_content = config_content.replace("ip_for_replace", HOST_IP)
    config_content = config_content.replace("port_for_replace", str(HOST_PORT))
    config_content = config_content.replace("outputlen_for_replace", str(output_len))
    config_content = config_content.replace("concurrency_for_replace", str(concurrency))
    config_content = config_content.replace(
        "generation_kwargs_for_replace", generation_kwargs.expandtabs(4)
    )

    # 写入临时文件
    temp_api_path = os.path.join(SCRIPT_DIR, "temp_api.py")
    with open(temp_api_path, 'w') as f:
        f.write(config_content)

    # 软链接到 aisbench 配置目录
    target_path = os.path.join(
        WORK_PATH,
        "ais_bench/benchmark/configs/models/vllm_api/vllm_api_chat_temp.py"
    )
    symlink_force(temp_api_path, target_path)
    logger.info(
        f"API 配置已更新: concurrency={concurrency}, "
        f"request_rate={request_rate}, output_len={output_len}"
    )
```

- [ ] **Step 3: 验证函数定义无语法错误**

Run: `python3 -c "import ast; ast.parse(open('limit_bench.py').read()); print('OK')"`
Expected: `OK`

- [ ] **Step 4: Commit**

```bash
git add aisbench_auto_tools_prefix/limit_bench.py
git commit -m "feat: add dataset preparation and API config modification functions"
```

---

## Task 3: 单次测试执行与结果解析

**Files:**
- Modify: `aisbench_auto_tools_prefix/limit_bench.py`

- [ ] **Step 1: 实现 run_single_test 函数**

在已有函数之后添加：

```python
def build_aisbench_command():
    """构建 aisbench 性能测试命令"""
    cmd = (
        f"ais_bench --models vllm_api_chat_temp "
        f"--datasets gsm8k_gen_0_shot_cot_str_perf "
        f"--mode perf --summarizer {DEFAULT_PERFORMANCE_TEST} "
        f"--work-dir {OUTPUT_DIR} --debug --num-warmups 0 "
        f"2>&1 | tee aisbench.log"
    )
    return cmd


def parse_test_result(log_file="aisbench.log"):
    """
    解析 aisbench 日志，提取关键性能指标。
    返回 dict 包含 TTFT_avg, TTFT_P90, TPOT_avg, TPOT_P90, QPS 等。
    解析失败时返回 None。
    """
    result = {
        'TTFT_avg': None, 'TTFT_P90': None,
        'TPOT_avg': None, 'TPOT_P90': None,
        'QPS': None, 'output_throughput': None,
        'total_time': None, 'total_requests': None,
        'concurrency': None, 'request_rate': None,
    }

    try:
        with open(log_file, 'r') as f:
            lines = f.readlines()

        for line in lines:
            if "TTFT" in line:
                matches = re.findall(r'(\d+\.\d+)', line)
                if len(matches) >= 6:
                    result['TTFT_avg'] = float(matches[0])
                    result['TTFT_P90'] = float(matches[5])

            if "TPOT" in line:
                matches = re.findall(r'(\d+\.\d+)', line)
                if len(matches) >= 6:
                    result['TPOT_avg'] = float(matches[0])
                    result['TPOT_P90'] = float(matches[5])

            if "Benchmark Duration" in line:
                matches = re.findall(r'(\d+\.\d+)', line)
                if matches:
                    result['total_time'] = float(matches[0]) / 1000  # ms -> s

            if "Concurrency" in line and "Max" not in line:
                matches = re.findall(r'(\d+\.\d+)', line)
                if matches:
                    result['concurrency'] = float(matches[0])

            if "Request Throughput" in line:
                matches = re.findall(r'(\d+\.\d+)', line)
                if matches:
                    result['QPS'] = float(matches[0])

            if "Output Token Throughput" in line:
                matches = re.findall(r'(\d+\.\d+)', line)
                if matches:
                    result['output_throughput'] = float(matches[0])

            if "Total Requests" in line:
                matches = re.findall(r'(\d+\.?\d*)', line)
                if matches:
                    result['total_requests'] = float(matches[0])

        # 校验关键字段
        if result['TTFT_avg'] is None or result['TPOT_avg'] is None:
            logger.warning("日志中未找到 TTFT 或 TPOT 指标，测试可能失败")
            return None

        return result

    except FileNotFoundError:
        logger.error(f"日志文件 {log_file} 不存在")
        return None
    except Exception as e:
        logger.error(f"解析日志失败: {e}")
        logger.debug(traceback.format_exc())
        return None


def check_constraints(result, ttft_limit, tpot_limit):
    """
    检查测试结果是否满足约束条件。
    limit 为 None 表示不限制该指标。
    返回 (pass: bool, details: str)
    """
    if result is None:
        return False, "测试失败，无法获取结果"

    details_parts = []
    passed = True

    if ttft_limit is not None:
        ttft_ok = result['TTFT_avg'] <= ttft_limit
        status = "PASS" if ttft_ok else "FAIL"
        details_parts.append(
            f"TTFT_avg={result['TTFT_avg']:.2f}ms "
            f"(limit={ttft_limit}ms) [{status}]"
        )
        if not ttft_ok:
            passed = False

    if tpot_limit is not None:
        tpot_ok = result['TPOT_avg'] <= tpot_limit
        status = "PASS" if tpot_ok else "FAIL"
        details_parts.append(
            f"TPOT_avg={result['TPOT_avg']:.2f}ms "
            f"(limit={tpot_limit}ms) [{status}]"
        )
        if not tpot_ok:
            passed = False

    return passed, "; ".join(details_parts)


def run_single_test(concurrency, request_rate, output_len, test_type,
                    enable_think, warmup_rounds=3, npu_num=1):
    """
    执行一次完整的测试（含 warmup）。
    返回解析后的结果 dict，失败返回 None。
    """
    # 更新 API 配置
    modify_api_config(concurrency, request_rate, output_len, test_type,
                      enable_think)

    cmd = build_aisbench_command()

    # Warmup 阶段
    for i in range(warmup_rounds):
        logger.info(f"  Warmup 第 {i + 1}/{warmup_rounds} 轮...")
        ret = os.system(cmd)
        if ret != 0:
            logger.warning(f"  Warmup 第 {i + 1} 轮返回非零状态码: {ret}")

    # 正式测试
    logger.info(f"  正式测试开始...")
    ret = os.system(cmd)
    if ret != 0:
        logger.warning(f"  正式测试返回非零状态码: {ret}")

    # 解析结果
    result = parse_test_result("aisbench.log")
    if result:
        result['concurrency'] = concurrency
        result['request_rate'] = request_rate

    return result
```

- [ ] **Step 2: 验证函数定义无语法错误**

Run: `python3 -c "import ast; ast.parse(open('limit_bench.py').read()); print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add aisbench_auto_tools_prefix/limit_bench.py
git commit -m "feat: add single test execution with warmup and result parsing"
```

---

## Task 4: 模式 A — 二分搜索并发极限

**Files:**
- Modify: `aisbench_auto_tools_prefix/limit_bench.py`

- [ ] **Step 1: 实现 search_max_concurrency 函数**

在已有函数之后添加：

```python
def search_max_concurrency(args):
    """
    模式 A: request_rate=0，二分搜索满足 TTFT/TPOT 约束的最大并发数。
    返回 (best_concurrency, best_result, search_history)。
    """
    lo = args.min_concurrency
    hi = args.max_concurrency
    ttft_limit = args.ttft_limit
    tpot_limit = args.tpot_limit

    best_concurrency = 0
    best_result = None
    search_history = []  # 记录每步搜索结果

    logger.info("=" * 70)
    logger.info("模式 A: 二分搜索并发极限")
    logger.info(f"  搜索范围: [{lo}, {hi}]")
    logger.info(f"  TTFT 约束: {ttft_limit if ttft_limit else '不限制'} ms")
    logger.info(f"  TPOT 约束: {tpot_limit if tpot_limit else '不限制'} ms")
    logger.info(f"  request_rate: 0 (全量发送)")
    logger.info(f"  warmup 轮数: {args.warmup_rounds}")
    logger.info("=" * 70)

    step = 0
    while lo <= hi:
        step += 1
        mid = (lo + hi) // 2
        data_num = mid * 4

        logger.info(f"\n--- 第 {step} 步: concurrency={mid}, data_num={data_num} ---")

        # 准备数据集
        dataset_path = prepare_dataset(
            mid, args.input_len, MODEL_PATH, DATASET_PATH, args.dataset
        )
        setup_dataset_symlink(dataset_path, WORK_PATH)

        # 执行测试
        result = run_single_test(
            concurrency=mid,
            request_rate=0,
            output_len=args.output_len,
            test_type=args.test_type,
            enable_think=args.enable_think,
            warmup_rounds=args.warmup_rounds,
            npu_num=args.npu_num,
        )

        # 检查约束
        passed, details = check_constraints(result, ttft_limit, tpot_limit)

        # 记录搜索历史
        history_entry = {
            'step': step,
            'concurrency': mid,
            'data_num': data_num,
            'passed': passed,
            'details': details,
        }
        if result:
            history_entry.update({
                'TTFT_avg': result['TTFT_avg'],
                'TTFT_P90': result.get('TTFT_P90'),
                'TPOT_avg': result['TPOT_avg'],
                'TPOT_P90': result.get('TPOT_P90'),
                'QPS': result.get('QPS'),
                'output_throughput': result.get('output_throughput'),
            })
        search_history.append(history_entry)

        status_str = "PASS" if passed else "FAIL"
        logger.info(f"  结果: [{status_str}] {details}")
        if result:
            logger.info(
                f"  QPS={result.get('QPS', 'N/A')}, "
                f"Output Throughput={result.get('output_throughput', 'N/A')} tok/s"
            )

        if passed:
            best_concurrency = mid
            best_result = result
            lo = mid + 1
            logger.info(f"  -> 满足约束，尝试更高并发 (lo={lo})")
        else:
            hi = mid - 1
            logger.info(f"  -> 不满足约束，降低并发 (hi={hi})")

    return best_concurrency, best_result, search_history
```

- [ ] **Step 2: 验证函数定义无语法错误**

Run: `python3 -c "import ast; ast.parse(open('limit_bench.py').read()); print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add aisbench_auto_tools_prefix/limit_bench.py
git commit -m "feat: add binary search for max concurrency (mode A)"
```

---

## Task 5: 模式 B — 二分搜索 QPS 极限

**Files:**
- Modify: `aisbench_auto_tools_prefix/limit_bench.py`

- [ ] **Step 1: 实现 search_max_request_rate 函数**

在已有函数之后添加：

```python
def search_max_request_rate(args):
    """
    模式 B: 固定 concurrency 为高值，二分搜索满足 TTFT/TPOT 约束的最大 request_rate。
    数据集按 concurrency * 4 一次性生成。
    返回 (best_rate, best_result, search_history)。
    """
    concurrency = args.concurrency
    lo = args.min_request_rate
    hi = args.max_request_rate
    tolerance = args.request_rate_tolerance
    ttft_limit = args.ttft_limit
    tpot_limit = args.tpot_limit
    data_num = concurrency * 4

    best_rate = 0.0
    best_result = None
    search_history = []

    logger.info("=" * 70)
    logger.info("模式 B: 二分搜索 QPS 极限")
    logger.info(f"  固定并发数: {concurrency}")
    logger.info(f"  数据集条数: {data_num} (concurrency × 4)")
    logger.info(f"  request_rate 搜索范围: [{lo}, {hi}]")
    logger.info(f"  搜索精度: {tolerance}")
    logger.info(f"  TTFT 约束: {ttft_limit if ttft_limit else '不限制'} ms")
    logger.info(f"  TPOT 约束: {tpot_limit if tpot_limit else '不限制'} ms")
    logger.info(f"  warmup 轮数: {args.warmup_rounds}")
    logger.info("=" * 70)

    # 一次性生成数据集（按固定 concurrency 的最大需求）
    logger.info(f"\n准备数据集 ({data_num} 条)...")
    dataset_path = prepare_dataset(
        concurrency, args.input_len, MODEL_PATH, DATASET_PATH, args.dataset
    )
    setup_dataset_symlink(dataset_path, WORK_PATH)

    step = 0
    while (hi - lo) > tolerance:
        step += 1
        mid = round((lo + hi) / 2, 2)

        logger.info(
            f"\n--- 第 {step} 步: request_rate={mid}, "
            f"concurrency={concurrency} ---"
        )

        # 执行测试
        result = run_single_test(
            concurrency=concurrency,
            request_rate=mid,
            output_len=args.output_len,
            test_type=args.test_type,
            enable_think=args.enable_think,
            warmup_rounds=args.warmup_rounds,
            npu_num=args.npu_num,
        )

        # 检查约束
        passed, details = check_constraints(result, ttft_limit, tpot_limit)

        # 记录搜索历史
        history_entry = {
            'step': step,
            'concurrency': concurrency,
            'request_rate': mid,
            'data_num': data_num,
            'passed': passed,
            'details': details,
        }
        if result:
            history_entry.update({
                'TTFT_avg': result['TTFT_avg'],
                'TTFT_P90': result.get('TTFT_P90'),
                'TPOT_avg': result['TPOT_avg'],
                'TPOT_P90': result.get('TPOT_P90'),
                'QPS': result.get('QPS'),
                'output_throughput': result.get('output_throughput'),
            })
        search_history.append(history_entry)

        status_str = "PASS" if passed else "FAIL"
        logger.info(f"  结果: [{status_str}] {details}")
        if result:
            logger.info(
                f"  QPS={result.get('QPS', 'N/A')}, "
                f"Output Throughput={result.get('output_throughput', 'N/A')} tok/s"
            )

        if passed:
            best_rate = mid
            best_result = result
            lo = mid + tolerance
            logger.info(f"  -> 满足约束，尝试更高请求率 (lo={lo})")
        else:
            hi = mid - tolerance
            logger.info(f"  -> 不满足约束，降低请求率 (hi={hi})")

    return best_rate, best_result, search_history
```

- [ ] **Step 2: 验证函数定义无语法错误**

Run: `python3 -c "import ast; ast.parse(open('limit_bench.py').read()); print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add aisbench_auto_tools_prefix/limit_bench.py
git commit -m "feat: add binary search for max request rate (mode B)"
```

---

## Task 6: 结果报告与 main 入口

**Files:**
- Modify: `aisbench_auto_tools_prefix/limit_bench.py`

- [ ] **Step 1: 实现 print_summary 和 save_search_history 函数**

在已有函数之后添加：

```python
def print_search_history(history, mode):
    """打印二分搜索过程的汇总表格"""
    print("\n" + "=" * 100)
    print("二分搜索过程记录")
    print("=" * 100)

    if mode == 'concurrency':
        header = (
            f"{'Step':>4} | {'Concurrency':>11} | {'DataNum':>7} | "
            f"{'TTFT avg':>10} | {'TPOT avg':>10} | {'QPS':>8} | "
            f"{'Out Thr':>10} | {'Result':>6}"
        )
    else:
        header = (
            f"{'Step':>4} | {'ReqRate':>8} | {'CC':>6} | {'DataNum':>7} | "
            f"{'TTFT avg':>10} | {'TPOT avg':>10} | {'QPS':>8} | "
            f"{'Out Thr':>10} | {'Result':>6}"
        )

    print(header)
    print("-" * 100)

    for entry in history:
        ttft = f"{entry.get('TTFT_avg', 'N/A')}" if entry.get('TTFT_avg') is not None else "N/A"
        tpot = f"{entry.get('TPOT_avg', 'N/A')}" if entry.get('TPOT_avg') is not None else "N/A"
        qps = f"{entry.get('QPS', 'N/A')}" if entry.get('QPS') is not None else "N/A"
        out_thr = f"{entry.get('output_throughput', 'N/A')}" if entry.get('output_throughput') is not None else "N/A"
        status = "PASS" if entry['passed'] else "FAIL"

        if mode == 'concurrency':
            row = (
                f"{entry['step']:>4} | {entry['concurrency']:>11} | "
                f"{entry['data_num']:>7} | {ttft:>10} | {tpot:>10} | "
                f"{qps:>8} | {out_thr:>10} | {status:>6}"
            )
        else:
            row = (
                f"{entry['step']:>4} | {entry['request_rate']:>8.2f} | "
                f"{entry['concurrency']:>6} | {entry['data_num']:>7} | "
                f"{ttft:>10} | {tpot:>10} | {qps:>8} | {out_thr:>10} | "
                f"{status:>6}"
            )
        print(row)

    print("=" * 100)


def print_final_result(mode, best_value, best_result, args):
    """打印最终结果"""
    print("\n" + "=" * 70)
    print("最终结果")
    print("=" * 70)

    if best_value == 0 or best_result is None:
        print("未找到满足约束条件的配置，请考虑放宽约束或降低搜索范围。")
        print("=" * 70)
        return

    if mode == 'concurrency':
        print(f"  搜索模式: 并发极限 (request_rate=0)")
        print(f"  最大并发数: {best_value}")
    else:
        print(f"  搜索模式: QPS 极限 (concurrency={args.concurrency})")
        print(f"  最大请求率: {best_value:.2f} req/s")

    print(f"  TTFT avg: {best_result['TTFT_avg']:.2f} ms"
          f" (约束: {args.ttft_limit if args.ttft_limit else '不限制'} ms)")
    print(f"  TTFT P90: {best_result.get('TTFT_P90', 'N/A')} ms")
    print(f"  TPOT avg: {best_result['TPOT_avg']:.2f} ms"
          f" (约束: {args.tpot_limit if args.tpot_limit else '不限制'} ms)")
    print(f"  TPOT P90: {best_result.get('TPOT_P90', 'N/A')} ms")
    print(f"  QPS: {best_result.get('QPS', 'N/A')}")
    print(f"  Output Throughput: {best_result.get('output_throughput', 'N/A')} tok/s")
    print(f"  Total Time: {best_result.get('total_time', 'N/A')} s")
    print("=" * 70)


def save_search_history_csv(history, mode, filename="limit_bench_result.csv"):
    """将搜索历史保存为 CSV 文件"""
    import pandas as pd

    rows = []
    for entry in history:
        row = {
            'step': entry['step'],
            'concurrency': entry['concurrency'],
            'request_rate': entry.get('request_rate', 0),
            'data_num': entry['data_num'],
            'TTFT_avg': entry.get('TTFT_avg', ''),
            'TTFT_P90': entry.get('TTFT_P90', ''),
            'TPOT_avg': entry.get('TPOT_avg', ''),
            'TPOT_P90': entry.get('TPOT_P90', ''),
            'QPS': entry.get('QPS', ''),
            'output_throughput': entry.get('output_throughput', ''),
            'passed': entry['passed'],
            'details': entry['details'],
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(filename, index=False)
    logger.info(f"搜索历史已保存到 {filename}")
```

- [ ] **Step 2: 实现 main 函数和入口**

在文件末尾添加：

```python
def main():
    args = parse_arguments()

    logger.info("=" * 70)
    logger.info("AISBench 极限测试工具 — TTFT/TPOT 约束下自动逼近极限")
    logger.info("=" * 70)
    logger.info(f"搜索模式: {args.mode}")
    logger.info(f"输入长度: {args.input_len}")
    logger.info(f"输出长度: {args.output_len}")
    logger.info(f"TTFT 约束: {args.ttft_limit if args.ttft_limit else '不限制'} ms")
    logger.info(f"TPOT 约束: {args.tpot_limit if args.tpot_limit else '不限制'} ms")
    logger.info(f"测试类型: {args.test_type}")
    logger.info(f"Warmup 轮数: {args.warmup_rounds}")
    logger.info(f"思考模式: {args.enable_think}")

    start_time = time.time()

    if args.mode == 'concurrency':
        best_value, best_result, history = search_max_concurrency(args)
        print_search_history(history, 'concurrency')
        print_final_result('concurrency', best_value, best_result, args)
    else:
        best_value, best_result, history = search_max_request_rate(args)
        print_search_history(history, 'request_rate')
        print_final_result('request_rate', best_value, best_result, args)

    # 保存搜索历史
    save_search_history_csv(history, args.mode)

    elapsed = time.time() - start_time
    logger.info(f"总耗时: {elapsed:.1f} 秒 ({elapsed / 60:.1f} 分钟)")


if __name__ == '__main__':
    main()
```

- [ ] **Step 3: 验证完整脚本无语法错误**

Run: `python3 -c "import ast; ast.parse(open('limit_bench.py').read()); print('OK')"`
Expected: `OK`

- [ ] **Step 4: 验证 --help 输出完整**

Run: `python3 limit_bench.py --help`
Expected: 打印所有参数说明，包括 mode、ttft_limit、tpot_limit 等

- [ ] **Step 5: Commit**

```bash
git add aisbench_auto_tools_prefix/limit_bench.py
git commit -m "feat: add result reporting, CSV export, and main entry point"
```

---

## Task 7: 集成验证与边界测试

**Files:**
- Modify: `aisbench_auto_tools_prefix/limit_bench.py`

- [ ] **Step 1: 验证参数校验 — 不提供任何约束**

Run: `python3 limit_bench.py --mode concurrency --input_len 2048 --output_len 512`
Expected: 报错退出，提示 "至少需要指定 --ttft_limit 或 --tpot_limit 中的一个"

- [ ] **Step 2: 验证参数校验 — 只提供 TTFT 约束**

Run: `python3 limit_bench.py --mode concurrency --input_len 2048 --output_len 512 --ttft_limit 200 --max_concurrency 2 --warmup_rounds 0`
Expected: 脚本正常启动，日志显示 "TPOT 约束: 不限制"，开始二分搜索（如果推理服务可达则执行测试，否则报连接错误）

- [ ] **Step 3: 验证参数校验 — 只提供 TPOT 约束**

Run: `python3 limit_bench.py --mode concurrency --input_len 2048 --output_len 512 --tpot_limit 50 --max_concurrency 2 --warmup_rounds 0`
Expected: 脚本正常启动，日志显示 "TTFT 约束: 不限制"

- [ ] **Step 4: 验证模式 B 参数**

Run: `python3 limit_bench.py --mode request_rate --input_len 2048 --output_len 512 --ttft_limit 200 --tpot_limit 50 --concurrency 256 --max_request_rate 10 --warmup_rounds 0`
Expected: 脚本正常启动，日志显示 "模式 B: 二分搜索 QPS 极限"，固定并发 256，数据集 1024 条

- [ ] **Step 5: 检查完整代码的最终结构**

确认 `limit_bench.py` 包含以下函数（按顺序）：
1. `parse_arguments()`
2. `symlink_force()`
3. `prepare_dataset()`
4. `setup_dataset_symlink()`
5. `modify_api_config()`
6. `build_aisbench_command()`
7. `parse_test_result()`
8. `check_constraints()`
9. `run_single_test()`
10. `search_max_concurrency()`
11. `search_max_request_rate()`
12. `print_search_history()`
13. `print_final_result()`
14. `save_search_history_csv()`
15. `main()`

- [ ] **Step 6: Final commit**

```bash
git add aisbench_auto_tools_prefix/limit_bench.py
git commit -m "feat: complete limit_bench.py with integration validation"
```

---

## 使用示例

### 场景 1: 找最大并发（TTFT ≤ 200ms 且 TPOT ≤ 50ms）

```bash
python3 limit_bench.py --mode concurrency \
    --input_len 2048 --output_len 512 \
    --ttft_limit 200 --tpot_limit 50 \
    --min_concurrency 1 --max_concurrency 2048
```

### 场景 2: 只限制 TTFT ≤ 100ms，找最大并发

```bash
python3 limit_bench.py --mode concurrency \
    --input_len 1024 --output_len 256 \
    --ttft_limit 100
```

### 场景 3: 找最大 QPS（TTFT ≤ 200ms，固定并发 1024）

```bash
python3 limit_bench.py --mode request_rate \
    --input_len 2048 --output_len 512 \
    --ttft_limit 200 \
    --concurrency 1024 \
    --min_request_rate 1 --max_request_rate 100
```

### 场景 4: 双约束找最大 QPS

```bash
python3 limit_bench.py --mode request_rate \
    --input_len 2048 --output_len 512 \
    --ttft_limit 200 --tpot_limit 50 \
    --concurrency 2048
```

### 场景 5: 使用已有数据集 + 思考模式

```bash
python3 limit_bench.py --mode concurrency \
    --input_len 2048 --output_len 1024 \
    --ttft_limit 500 --tpot_limit 100 \
    --dataset /path/to/my_dataset.jsonl \
    --enable_think --warmup_rounds 5
```
