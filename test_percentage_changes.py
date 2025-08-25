#!/usr/bin/env python3
"""
Test the percentage-based weight update system.
Scenario: Current weights [4, 2, 2, 2] with only traffic being FALSE.
Expected: Traffic weight should increase by ~40%, others decrease by ~25%.
"""

import json
import os
import numpy as np
from core.ppo_optimizer import smart_feedback_weight_update, save_feedback_to_history

def test_percentage_based_changes():
    """Test the percentage-based weight update system."""
    print("🚀 TESTING PERCENTAGE-BASED WEIGHT UPDATES")
    print("="*60)
    print("Scenario: Current weights [4, 2, 2, 2] with only traffic being FALSE")
    print("Expected: Traffic weight increases by ~40%, others decrease by ~25%")
    print("="*60)
    
    # Clear existing weights
    weights_file = os.path.join("data", "ppo_weights.json")
    if os.path.exists(weights_file):
        os.remove(weights_file)
        print("Cleared existing weights")
    
    # Set initial weights manually to simulate [4, 2, 2, 2]
    # We need to normalize these to sum to 1
    initial_weights = np.array([4, 2, 2, 2])
    normalized_weights = initial_weights / initial_weights.sum()
    
    # Save these as the current weights for the trip
    trip_key = "test_percentage_changes"
    all_weights = {trip_key: {
        'w1': float(normalized_weights[0]),
        'w2': float(normalized_weights[1]), 
        'w3': float(normalized_weights[2]),
        'w4': float(normalized_weights[3])
    }}
    
    # Save to file
    with open(weights_file, 'w') as f:
        json.dump(all_weights, f, indent=2)
    
    print(f"Initial weights: {all_weights[trip_key]}")
    print(f"Sum of weights: {sum(all_weights[trip_key].values()):.6f}")
    
    # Create feedback: only traffic is FALSE
    feedback = {
        "eta_ok": True,      # ETA is good
        "comfort_ok": True,   # Comfort is good  
        "traffic_ok": False,  # Traffic is bad
        "fuel_ok": True       # Fuel is good
    }
    
    print(f"\nFeedback: ETA={'✓' if feedback['eta_ok'] else '✗'}, Comfort={'✓' if feedback['comfort_ok'] else '✗'}, Traffic={'✓' if feedback['traffic_ok'] else '✗'}, Fuel={'✓' if feedback['fuel_ok'] else '✗'}")
    
    # Save feedback to history
    save_feedback_to_history(trip_key, feedback)
    
    # Get updated weights using the percentage-based system
    new_weights = smart_feedback_weight_update(trip_key, [feedback])
    
    print(f"\nResulting weights: {new_weights}")
    
    # Analyze the percentage changes
    print(f"\n📊 PERCENTAGE CHANGE ANALYSIS:")
    print("="*40)
    
    old_w = all_weights[trip_key]
    new_w = new_weights
    
    for i, (name, old_val, new_val) in enumerate([
        ("ETA (w1)", old_w['w1'], new_w['w1']),
        ("Comfort (w2)", old_w['w2'], new_w['w2']),
        ("Traffic (w3)", old_w['w3'], new_w['w3']),
        ("Fuel (w4)", old_w['w4'], new_w['w4'])
    ]):
        change = new_val - old_val
        change_percent = (change / old_val) * 100 if old_val > 0 else 0
        
        status = "INCREASE" if change > 0 else "DECREASE"
        print(f"{name}: {old_val:.4f} → {new_val:.4f} ({change:+.4f}, {change_percent:+.1f}%) [{status}]")
    
    # Check if the changes match expectations
    print(f"\n✅ VERIFICATION:")
    print("="*40)
    
    # Traffic should increase by ~40%
    traffic_change = new_w['w3'] - old_w['w3']
    traffic_change_percent = (traffic_change / old_w['w3']) * 100
    
    if traffic_change_percent > 30:  # Allow some tolerance
        print(f"✅ Traffic weight increased by {traffic_change_percent:.1f}% (expected ~40%)")
    else:
        print(f"❌ Traffic weight only increased by {traffic_change_percent:.1f}% (expected ~40%)")
    
    # Other weights should decrease by ~25%
    other_weights_ok = True
    for name, old_val, new_val in [
        ("ETA", old_w['w1'], new_w['w1']),
        ("Comfort", old_w['w2'], new_w['w2']),
        ("Fuel", old_w['w4'], new_w['w4'])
    ]:
        change_percent = ((new_val - old_val) / old_val) * 100
        if change_percent > -10:  # Should decrease by ~25%, allow some tolerance
            print(f"❌ {name} weight decreased by only {change_percent:.1f}% (expected ~-25%)")
            other_weights_ok = False
        else:
            print(f"✅ {name} weight decreased by {change_percent:.1f}% (expected ~-25%)")
    
    if other_weights_ok:
        print("\n🎉 ALL CHANGES MATCH EXPECTATIONS!")
    else:
        print("\n⚠️  Some changes don't match expectations")
    
    # Verify weights still sum to 1
    total_weight = sum(new_w.values())
    print(f"\nSum of final weights: {total_weight:.6f}")
    if abs(total_weight - 1.0) < 0.001:
        print("✅ Weights still sum to 1.0")
    else:
        print(f"❌ Weights don't sum to 1.0 (sum = {total_weight})")

if __name__ == "__main__":
    test_percentage_based_changes()

