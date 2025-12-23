#!/usr/bin/env python3
"""
Extended Dispensing Machine Diagnostic Tool
Tests both Holding Registers (FC03) and Input Registers (FC04)
Also scans wider register range to find any data
"""

from pymodbus.client import ModbusTcpClient
import struct
import sys

# ============ CONFIGURATION ============
MACHINE_IP = "192.168.13.195"
MODBUS_PORT = 502
SLAVE_ID = 1

# Register addresses from configuration
KNOWN_ADDRESSES = [100, 102, 104, 106, 108, 112, 114, 116, 118, 123, 125]


def scan_registers(client, read_func, func_name, start=0, end=300, slave_id=1):
    """Scan a range of registers to find any non-zero data."""
    print(f"\n{'='*60}")
    print(f"Scanning {func_name} (registers {start}-{end})")
    print('='*60)
    
    non_zero = []
    error_ranges = []
    last_error_start = None
    
    for addr in range(start, end):
        try:
            result = read_func(address=addr, count=1, slave=slave_id)
            if not result.isError():
                if result.registers[0] != 0:
                    non_zero.append((addr, result.registers[0]))
                if last_error_start is not None:
                    error_ranges.append((last_error_start, addr - 1))
                    last_error_start = None
            else:
                if last_error_start is None:
                    last_error_start = addr
        except Exception as e:
            if last_error_start is None:
                last_error_start = addr
    
    if last_error_start is not None:
        error_ranges.append((last_error_start, end - 1))
    
    if non_zero:
        print(f"\n  ✅ NON-ZERO REGISTERS FOUND:")
        for addr, val in non_zero:
            # Try to interpret as ASCII
            ascii_repr = ""
            try:
                high = (val >> 8) & 0xFF
                low = val & 0xFF
                if 32 <= high <= 126:
                    ascii_repr += chr(high)
                if 32 <= low <= 126:
                    ascii_repr += chr(low)
                if ascii_repr:
                    ascii_repr = f" (ASCII: '{ascii_repr}')"
            except:
                pass
            print(f"    Register {addr}: {val} (0x{val:04X}){ascii_repr}")
    else:
        print(f"\n  ⚠️  No non-zero registers found in range {start}-{end}")
    
    if error_ranges:
        print(f"\n  Error ranges (inaccessible):")
        for s, e in error_ranges[:5]:
            print(f"    {s}-{e}")
    
    return non_zero


def test_coils_and_discrete(client, slave_id=1):
    """Test reading coils and discrete inputs."""
    print(f"\n{'='*60}")
    print("Testing Coils (FC01) and Discrete Inputs (FC02)")
    print('='*60)
    
    # Test coils at known addresses
    for addr in [100, 102, 104, 106, 108]:
        try:
            result = client.read_coils(address=addr, count=16, slave=slave_id)
            if not result.isError():
                bits = result.bits[:16]
                val = sum(b << i for i, b in enumerate(bits))
                if val != 0:
                    print(f"  Coils {addr}: {val} (binary: {bin(val)})")
        except:
            pass
    
    # Test discrete inputs
    for addr in [100, 102, 104, 106, 108]:
        try:
            result = client.read_discrete_inputs(address=addr, count=16, slave=slave_id)
            if not result.isError():
                bits = result.bits[:16]
                val = sum(b << i for i, b in enumerate(bits))
                if val != 0:
                    print(f"  Discrete {addr}: {val} (binary: {bin(val)})")
        except:
            pass


def main():
    print("="*60)
    print("EXTENDED DISPENSING MACHINE DIAGNOSTIC")
    print(f"Target: {MACHINE_IP}:{MODBUS_PORT}")
    print("="*60)
    
    client = ModbusTcpClient(MACHINE_IP, port=MODBUS_PORT, timeout=5)
    
    if not client.connect():
        print("❌ Failed to connect!")
        sys.exit(1)
    
    print("✅ Connected successfully!")
    
    # Test 1: Holding Registers (FC03) - what we tested before
    print("\n" + "="*60)
    print("TEST 1: HOLDING REGISTERS (Function Code 03)")
    print("="*60)
    non_zero_holding = scan_registers(
        client, 
        client.read_holding_registers, 
        "Holding Registers",
        start=0, 
        end=300,
        slave_id=SLAVE_ID
    )
    
    # Test 2: Input Registers (FC04) - THIS IS OFTEN USED FOR READ-ONLY DATA
    print("\n" + "="*60)
    print("TEST 2: INPUT REGISTERS (Function Code 04)")
    print("This is commonly used for sensor/measurement data!")
    print("="*60)
    non_zero_input = scan_registers(
        client, 
        client.read_input_registers, 
        "Input Registers",
        start=0, 
        end=300,
        slave_id=SLAVE_ID
    )
    
    # Test 3: Coils and Discrete Inputs
    test_coils_and_discrete(client, SLAVE_ID)
    
    # Test 4: Try different Modbus TCP unit IDs more thoroughly
    print("\n" + "="*60)
    print("TEST 4: Trying Unit IDs 1-10 on Input Registers")
    print("="*60)
    for unit_id in range(1, 11):
        try:
            result = client.read_input_registers(address=100, count=1, slave=unit_id)
            if not result.isError():
                val = result.registers[0]
                status = "✅" if val != 0 else "⚪"
                print(f"  Unit ID {unit_id}: {status} value={val}")
        except Exception as e:
            print(f"  Unit ID {unit_id}: ❌ Error")
    
    # Summary
    print("\n" + "="*60)
    print("DIAGNOSTIC SUMMARY")
    print("="*60)
    
    if non_zero_holding:
        print(f"✅ Found {len(non_zero_holding)} non-zero HOLDING registers")
    else:
        print("⚠️  All HOLDING registers are zero")
    
    if non_zero_input:
        print(f"✅ Found {len(non_zero_input)} non-zero INPUT registers")
    else:
        print("⚠️  All INPUT registers are zero")
    
    if not non_zero_holding and not non_zero_input:
        print("\n" + "-"*60)
        print("ALL REGISTERS ARE ZERO - Possible reasons:")
        print("-"*60)
        print("1. Machine is idle/not running production")
        print("2. Data upload (数据上报) not enabled in machine settings")
        print("3. Machine PLC program not writing to Modbus registers")
        print("4. Modbus mapping not configured in machine")
        print("\n👉 ACTION: Check machine's HMI/control panel for:")
        print("   - 数据上报 (Data Upload) settings")
        print("   - Modbus mapping configuration")
        print("   - Start a test production cycle")
    
    client.close()
    print("\n" + "="*60)
    print("DIAGNOSTIC COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()