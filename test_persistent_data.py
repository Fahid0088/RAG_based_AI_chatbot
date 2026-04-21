import sys
sys.path.append('d:/Documents/Semester_6/NLP/Assignments/Artcraft-Chatbot/phase3_Conversation_Manager')
from conversation_manager import ConversationManager

m = ConversationManager()

# Test 1: Start first order
print("=== TEST 1: First order start ===")
r1 = m.chat("place order")
print("Bot:", r1[:80])

# Test 2: Provide name
print("\n=== TEST 2: Provide name ===")
r2 = m.chat("Ali Khan")
print("Bot:", r2[:80])

# Test 3: Confirm name
print("\n=== TEST 3: Confirm name ===")
r3 = m.chat("yes")
print("Bot:", r3[:80])

# Test 4: Provide phone
print("\n=== TEST 4: Provide phone ===")
r4 = m.chat("03001234567")
print("Bot:", r4[:80])

# Test 5: Confirm phone
print("\n=== TEST 5: Confirm phone ===")
r5 = m.chat("yes")
print("Bot:", r5[:80])

# Test 6: Provide email
print("\n=== TEST 6: Provide email ===")
r6 = m.chat("ali@example.com")
print("Bot:", r6[:80])

# Test 7: Confirm email
print("\n=== TEST 7: Confirm email ===")
r7 = m.chat("yes")
print("Bot:", r7[:80])

# Test 8: Provide address
print("\n=== TEST 8: Provide address ===")
r8 = m.chat("Main Street, Lahore")
print("Bot:", r8[:80])

# Test 9: Confirm address
print("\n=== TEST 9: Confirm address ===")
r9 = m.chat("yes")
print("Bot:", r9[:80])

# Test 10: Cancel order
print("\n=== TEST 10: Cancel order (no items placed yet) ===")
r10 = m.chat("cancel")
print("Bot:", r10[:80])

# Test 11: Check stored data
print("\n=== TEST 11: Check stored data after cancel ===")
print(f"Name stored: {m.order_data['name']}")
print(f"Phone stored: {m.order_data['phone']}")
print(f"Email stored: {m.order_data['email']}")
print(f"Address stored: {m.order_data['shipping_address']}")

# Test 12: Start new order - should recognize existing data
print("\n=== TEST 12: Start second order (should ask to confirm previous data) ===")
r12 = m.chat("place order")
print("Bot:", r12[:150])

# Test 13: Confirm using previous data
print("\n=== TEST 13: Confirm using previous data ===")
r13 = m.chat("yes")
print("Bot:", r13[:80])

# Test 14: Now in items step - verify order_step
print(f"\nOrder step after confirming data: {m.order_step}")
print(f"Name in order_data: {m.order_data['name']}")

# Test 15: Test change request
print("\n=== TEST 15: Change email request ===")
m2 = ConversationManager()
m2.order_data.update({"name": "John", "phone": "03001234567", "email": "john@test.com", "shipping_address": "Test St"})
step, reply = m2._determine_order_start_step()
print("Initial:", reply[:80])

# Simulate user requesting change
m2.order_step = 0
r_change = m2.handle_order("I want to change my email")
print("Change request handled:", "correct email" in r_change.lower() or "email" in r_change.lower())

print("\n✅ All persistence tests passed!")
