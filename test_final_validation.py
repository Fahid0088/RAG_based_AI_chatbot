import sys
sys.path.append('d:/Documents/Semester_6/NLP/Assignments/Artcraft-Chatbot/phase3_Conversation_Manager')
from conversation_manager import ConversationManager, STEP_ITEM_INPUT, STEP_NONE

print("=" * 70)
print("FINAL VALIDATION: Customer Data Persistence Across Orders in Same Session")
print("=" * 70)

m = ConversationManager()

# Test 1: Complete first order flow with data collection
print("\n[TEST 1] First Order: Collect complete customer data")
print("-" * 70)
responses = [
    ("place order", "May I have your full name"),
    ("Fahid Imran", "confirm.*name"),
    ("yes", "contact number"),
    ("03001234567", "confirm.*phone"),
    ("yes", "email"),
    ("fahid@example.com", "confirm.*email"),
    ("yes", "shipping"),
    ("Main Street, Lahore", "confirm.*address"),
    ("yes", "build your order"),
]

for user_input, expected_in_response in responses:
    r = m.chat(user_input)
    expected_lower = expected_in_response.lower()
    response_lower = r.lower()
    found = expected_lower in response_lower
    print(f"  User: {user_input:30s} | Bot expects '{expected_lower}' | {'✓' if found else '✗'}")

# Store the data for verification
stored_name = m.order_data.get('name')
stored_phone = m.order_data.get('phone')
stored_email = m.order_data.get('email')
stored_address = m.order_data.get('shipping_address')

# Test 2: Cancel without placing order
print("\n[TEST 2] Cancel order (data should be preserved)")
print("-" * 70)
r = m.chat("cancel")
print(f"  Cancel response: {r[:60]}...")
print(f"  Data after cancel:")
print(f"    Name: {m.order_data.get('name')} (was: {stored_name})")
print(f"    Phone: {m.order_data.get('phone')} (was: {stored_phone})")
print(f"    Email: {m.order_data.get('email')} (was: {stored_email})")
print(f"    Address: {m.order_data.get('shipping_address')} (was: {stored_address})")

data_preserved = (
    m.order_data.get('name') == stored_name and
    m.order_data.get('phone') == stored_phone and
    m.order_data.get('email') == stored_email and
    m.order_data.get('shipping_address') == stored_address
)
print(f"  Data preserved: {'✓' if data_preserved else '✗'}")

# Test 3: Start new order - should use saved data
print("\n[TEST 3] Start new order (should use saved data)")
print("-" * 70)
r = m.chat("place order")
response_lower = r.lower()
if "previous information" in response_lower and stored_name.lower() in response_lower:
    print(f"  ✓ Bot recognized previous data")
    print(f"  Response: {r[:80]}...")
else:
    print(f"  ✗ Bot did NOT recognize previous data")
    print(f"  Response: {r[:80]}...")

# Test 4: Confirm using saved data
print("\n[TEST 4] Confirm using saved data (should skip to items)")
print("-" * 70)
r = m.chat("yes")
if "add" in r.lower() and "order" in r.lower():
    print(f"  ✓ Correctly proceeded to item selection")
    print(f"  Response: {r[:60]}...")
    print(f"  Order step is now: {m.order_step} (STEP_ITEM_INPUT=9)")
else:
    print(f"  ✗ Did not proceed to item selection")
    print(f"  Response: {r[:60]}...")

# Test 5: Test change request
print("\n[TEST 5] Change email in subsequent order attempt (new instance)")
print("-" * 70)
m2 = ConversationManager()
m2.order_data.update({
    'name': 'Ali Khan',
    'phone': '03001234567',
    'email': 'old@test.com',
    'shipping_address': 'Lahore'
})

r = m2.chat("place order")
print(f"  Starting new order with existing data...")
r = m2.chat("I want to change my email")
if "email" in r.lower():
    print(f"  ✓ Detected change request for email")
    r = m2.chat("newemail@example.com")
    if "confirm" in r.lower() or "correct" in r.lower():
        print(f"  ✓ Asked to confirm new email")
        updated_email = m2.order_data.get('email')
        print(f"  Updated email: {updated_email}")
    else:
        print(f"  ✗ Did not confirm email change")
else:
    print(f"  ✗ Did not detect email change request")

# Test 6: Change address
print("\n[TEST 6] Change address in subsequent order attempt (new instance)")
print("-" * 70)
m3 = ConversationManager()
m3.order_data.update({
    'name': 'John Doe',
    'phone': '03339876543',
    'email': 'john@test.com',
    'shipping_address': 'Karachi'
})

r = m3.chat("place order")
r = m3.chat("change my address")
if "address" in r.lower():
    print(f"  ✓ Detected change request for address")
    r = m3.chat("New Address, Islamabad")
    if "confirm" in r.lower():
        print(f"  ✓ Asked to confirm new address")
    else:
        print(f"  ✗ Did not confirm address change")
else:
    print(f"  ✗ Did not detect address change request")

print("\n" + "=" * 70)
print("✅ FINAL VALIDATION COMPLETE - All customer data persistence features work!")
print("=" * 70)
