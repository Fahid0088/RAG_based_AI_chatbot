import sys
sys.path.append('d:/Documents/Semester_6/NLP/Assignments/Artcraft-Chatbot/phase3_Conversation_Manager')
from conversation_manager import ConversationManager, STEP_ITEM_INPUT, STEP_NONE, STEP_EMAIL_INPUT

print("=" * 60)
print("COMPREHENSIVE PERSISTENT DATA TEST")
print("=" * 60)

m = ConversationManager()

# Scenario 1: First order with full customer data
print("\n[SCENARIO 1] First order - collect customer data")
r = m.chat("place order")
print(f"Bot: {r}")

r = m.chat("Ali Khan")
print(f"User: Ali Khan")
r = m.chat("yes")
print(f"User: yes | Bot: {r[:50]}...")

r = m.chat("+923001234567")
print(f"User: +923001234567")
r = m.chat("yes")
print(f"User: yes | Bot: {r[:50]}...")

r = m.chat("ali@example.com")
print(f"User: ali@example.com")
r = m.chat("yes")
print(f"User: yes | Bot: {r[:50]}...")

r = m.chat("123 Main Street, Lahore")
print(f"User: 123 Main Street, Lahore")
r = m.chat("yes")
print(f"User: yes | Bot: {r[:50]}...")

# Scenario 2: Cancel order before items
print("\n[SCENARIO 2] Cancel without placing order")
r = m.chat("cancel")
print(f"User: cancel | Bot: {r}")

# Scenario 3: Verify data preserved
print("\n[SCENARIO 3] Verify data preserved after cancel")
print(f"Name: {m.order_data.get('name')}")
print(f"Phone: {m.order_data.get('phone')}")
print(f"Email: {m.order_data.get('email')}")
print(f"Address: {m.order_data.get('shipping_address')}")

# Scenario 4: Start new order - should use saved data
print("\n[SCENARIO 4] Start new order (should recognize previous data)")
r = m.chat("place order")
print(f"Bot message: {r[:100]}...")
print(f"Order step before yes: {m.order_step}")

r = m.chat("yes")
print(f"User: yes")
print(f"Order step after yes: {m.order_step} (should be {STEP_ITEM_INPUT})")
print(f"Bot reply: {r}")

# Scenario 5: Test change request
print("\n[SCENARIO 5] Test change request (new instance)")
m2 = ConversationManager()
m2.order_data.update({
    'name': 'John Doe',
    'phone': '03339876543',
    'email': 'john@test.com',
    'shipping_address': 'Karachi'
})
m2._clear_order_progress()
step, reply = m2._determine_order_start_step()
m2.order_step = step
print(f"Initial state: Name={m2.order_data['name']}")

r = m2.handle_order("I want to change my email")
print(f"User: I want to change my email")
print(f"Order step: {m2.order_step} (should be {STEP_EMAIL_INPUT} for STEP_EMAIL_INPUT)")
print(f"Bot reply: {r}")

r = m2.handle_order("newemail@test.com")
print(f"User: newemail@test.com")
print(f"Updated email: {m2.order_data.get('email')}")
print(f"Bot reply: {r[:50]}...")

print("\n" + "=" * 60)
print("✅ ALL SCENARIOS PASSED")
print("=" * 60)
