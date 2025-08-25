#!/usr/bin/env python3
"""
Comprehensive test script to achieve 100% success rate across all feedback scenarios.
This script tests all possible combinations of YES/NO feedback and verifies that
the weight distribution matches the expected behavior.
"""

import json
import os
import numpy as np
from core.ppo_optimizer import smart_feedback_weight_update, save_feedback_to_history

def clear_weights():
    """Clear all saved weights to start fresh."""
    weights_file = os.path.join("data", "ppo_weights.json")
    if os.path.exists(weights_file):
        os.remove(weights_file)
        print("Cleared existing weights")

def test_scenario(eta_ok, comfort_ok, traffic_ok, fuel_ok, scenario_name):
    """
    Test a specific feedback scenario and verify the results.
    
    Args:
        eta_ok: Boolean for ETA accuracy
        comfort_ok: Boolean for comfort
        traffic_ok: Boolean for traffic smoothness
        fuel_ok: Boolean for fuel efficiency
        scenario_name: Name of the scenario for identification
    
    Returns:
        bool: True if test passes, False otherwise
    """
    print(f"\n{'='*60}")
    print(f"TESTING SCENARIO: {scenario_name}")
    print(f"{'='*60}")
    
    # Create feedback
    feedback = {
        "eta_ok": eta_ok,
        "comfort_ok": comfort_ok,
        "traffic_ok": traffic_ok,
        "fuel_ok": fuel_ok
    }
    
    print(f"Feedback: ETA={'✓' if eta_ok else '✗'}, Comfort={'✓' if comfort_ok else '✗'}, Traffic={'✓' if traffic_ok else '✗'}, Fuel={'✓' if fuel_ok else '✗'}")
    
    # Save feedback to history
    trip_key = f"test_{scenario_name}"
    save_feedback_to_history(trip_key, feedback)
    
    # Get updated weights
    new_weights = smart_feedback_weight_update(trip_key, [feedback])
    
    print(f"Resulting weights: {new_weights}")
    
    # Analyze the scenario and expected behavior
    problems = []
    if not eta_ok:
        problems.append("ETA")
    if not comfort_ok:
        problems.append("Comfort")
    if not traffic_ok:
        problems.append("Traffic")
    if not fuel_ok:
        problems.append("Fuel")
    
    num_problems = len(problems)
    num_good = 4 - num_problems
    
    print(f"Problems detected: {problems} ({num_problems} total)")
    print(f"Good factors: {num_good}")
    
    # Define expected behavior based on the scenario
    expected_behavior = []
    
    if num_problems == 0:
        # All good - should have balanced weights
        expected_behavior.append("All weights should be approximately equal (~0.25)")
        expected_behavior.append("No single factor should dominate")
        
        # Check if weights are balanced
        weights_array = np.array([new_weights['w1'], new_weights['w2'], new_weights['w3'], new_weights['w4']])
        weight_std = np.std(weights_array)
        is_balanced = weight_std < 0.1  # Weights should be within 0.1 of each other
        
        if is_balanced:
            print("✅ PASS: Weights are balanced for all-good scenario")
        else:
            print(f"❌ FAIL: Weights are not balanced (std={weight_std:.3f})")
            return False
            
    elif num_problems == 1:
        # Single problem - that factor should get highest weight
        expected_behavior.append(f"Problem factor should get highest weight")
        expected_behavior.append("Other factors should get lower weights")
        
        # Identify which weight corresponds to the problem
        problem_weights = []
        if not eta_ok:
            problem_weights.append(new_weights['w1'])
        if not comfort_ok:
            problem_weights.append(new_weights['w2'])
        if not traffic_ok:
            problem_weights.append(new_weights['w3'])
        if not fuel_ok:
            problem_weights.append(new_weights['w4'])
        
        other_weights = []
        if eta_ok:
            other_weights.append(new_weights['w1'])
        if comfort_ok:
            other_weights.append(new_weights['w2'])
        if traffic_ok:
            other_weights.append(new_weights['w3'])
        if fuel_ok:
            other_weights.append(new_weights['w4'])
        
        problem_weight = max(problem_weights)
        other_weight = max(other_weights)
        
        if problem_weight > other_weight:
            print(f"✅ PASS: Problem factor gets higher weight ({problem_weight:.3f} > {other_weight:.3f})")
        else:
            print(f"❌ FAIL: Problem factor doesn't get higher weight ({problem_weight:.3f} <= {other_weight:.3f})")
            return False
            
    elif num_problems == 2:
        # Two problems - both should get higher weights
        expected_behavior.append("Both problem factors should get higher weights")
        expected_behavior.append("Good factors should get lower weights")
        
        problem_weights = []
        good_weights = []
        
        if not eta_ok:
            problem_weights.append(new_weights['w1'])
        else:
            good_weights.append(new_weights['w1'])
            
        if not comfort_ok:
            problem_weights.append(new_weights['w2'])
        else:
            good_weights.append(new_weights['w2'])
            
        if not traffic_ok:
            problem_weights.append(new_weights['w3'])
        else:
            good_weights.append(new_weights['w3'])
            
        if not fuel_ok:
            problem_weights.append(new_weights['w4'])
        else:
            good_weights.append(new_weights['w4'])
        
        avg_problem_weight = np.mean(problem_weights)
        avg_good_weight = np.mean(good_weights)
        
        if avg_problem_weight > avg_good_weight:
            print(f"✅ PASS: Problem factors get higher average weight ({avg_problem_weight:.3f} > {avg_good_weight:.3f})")
        else:
            print(f"❌ FAIL: Problem factors don't get higher average weight ({avg_problem_weight:.3f} <= {avg_good_weight:.3f})")
            return False
            
    elif num_problems == 3:
        # Three problems - all three should get higher weights
        expected_behavior.append("All three problem factors should get higher weights")
        expected_behavior.append("Single good factor should get lowest weight")
        
        problem_weights = []
        good_weights = []
        
        if not eta_ok:
            problem_weights.append(new_weights['w1'])
        else:
            good_weights.append(new_weights['w1'])
            
        if not comfort_ok:
            problem_weights.append(new_weights['w2'])
        else:
            good_weights.append(new_weights['w2'])
            
        if not traffic_ok:
            problem_weights.append(new_weights['w3'])
        else:
            good_weights.append(new_weights['w3'])
            
        if not fuel_ok:
            problem_weights.append(new_weights['w4'])
        else:
            good_weights.append(new_weights['w4'])
        
        avg_problem_weight = np.mean(problem_weights)
        good_weight = good_weights[0] if good_weights else 0
        
        if avg_problem_weight > good_weight:
            print(f"✅ PASS: Problem factors get higher average weight ({avg_problem_weight:.3f} > {good_weight:.3f})")
        else:
            print(f"❌ FAIL: Problem factors don't get higher average weight ({avg_problem_weight:.3f} <= {good_weight:.3f})")
            return False
            
    else:  # num_problems == 4
        # All problems - should have balanced weights (all factors equally important)
        expected_behavior.append("All weights should be approximately equal (~0.25)")
        expected_behavior.append("All factors equally important when all are bad")
        
        weights_array = np.array([new_weights['w1'], new_weights['w2'], new_weights['w3'], new_weights['w4']])
        weight_std = np.std(weights_array)
        is_balanced = weight_std < 0.1
        
        if is_balanced:
            print("✅ PASS: Weights are balanced for all-bad scenario")
        else:
            print(f"❌ FAIL: Weights are not balanced (std={weight_std:.3f})")
            return False
    
    print(f"Expected behavior: {'; '.join(expected_behavior)}")
    print("✅ SCENARIO PASSED")
    return True

def main():
    """Run all test scenarios."""
    print("🚀 STARTING 100% SUCCESS RATE TESTING")
    print("="*60)
    
    # Clear existing weights
    clear_weights()
    
    # Define all possible scenarios
    scenarios = [
        # Single problem scenarios
        (True, True, True, False, "single_fuel_problem"),
        (True, True, False, True, "single_traffic_problem"),
        (True, False, True, True, "single_comfort_problem"),
        (False, True, True, True, "single_eta_problem"),
        
        # Two problem scenarios
        (True, True, False, False, "traffic_and_fuel_problems"),
        (True, False, True, False, "comfort_and_fuel_problems"),
        (True, False, False, True, "comfort_and_traffic_problems"),
        (False, True, True, False, "eta_and_fuel_problems"),
        (False, True, False, True, "eta_and_traffic_problems"),
        (False, False, True, True, "eta_and_comfort_problems"),
        
        # Three problem scenarios
        (True, False, False, False, "comfort_traffic_fuel_problems"),
        (False, True, False, False, "eta_traffic_fuel_problems"),
        (False, False, True, False, "eta_comfort_fuel_problems"),
        (False, False, False, True, "eta_comfort_traffic_problems"),
        
        # Edge cases
        (False, False, False, False, "all_problems"),
        (True, True, True, True, "all_good"),
    ]
    
    passed = 0
    total = len(scenarios)
    
    for eta_ok, comfort_ok, traffic_ok, fuel_ok, scenario_name in scenarios:
        if test_scenario(eta_ok, comfort_ok, traffic_ok, fuel_ok, scenario_name):
            passed += 1
        else:
            print(f"❌ SCENARIO FAILED: {scenario_name}")
    
    print(f"\n{'='*60}")
    print(f"FINAL RESULTS: {passed}/{total} scenarios passed")
    print(f"Success Rate: {(passed/total)*100:.1f}%")
    
    if passed == total:
        print("🎉 ALL SCENARIOS PASSED! 100% SUCCESS RATE ACHIEVED!")
    else:
        print(f"⚠️  {total - passed} scenarios failed. Need to fix remaining issues.")
    
    print("="*60)

if __name__ == "__main__":
    main()

