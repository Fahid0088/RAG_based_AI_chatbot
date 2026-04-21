import sys
sys.path.append('d:/Documents/Semester_6/NLP/Assignments/Artcraft-Chatbot/phase3_Conversation_Manager')
from conversation_manager import ConversationManager, STEP_ITEM_INPUT, STEP_NONE

m = ConversationManager()

# Simulate SCENARIO 1-3
print("=== Setup: First order ===")
m.chat("place order")
m.chat("Ali Khan")
m.chat("yes")
m.chat("+923001234567")
m.chat("yes")
m.chat("ali@example.com")
m.chat("yes")
m.chat("123 Main Street, Lahore")
m.chat("yes")

# Cancel
m.chat("cancel")

# Verify data
print(f"After cancel - Name: {m.order_data.get('name')}")
print(f"After cancel - Phone: {m.order_data.get('phone')}")
print(f"After cancel - Email: {m.order_data.get('email')}")
print(f"After cancel - Address: {m.order_data.get('shipping_address')}")

# NOW test SCENARIO 4
print(f"\n=== Before place order (SCENARIO 4) ===")
print(f"order_data dict keys: {m.order_data.keys()}")
print(f"name in dict: {m.order_data.get('name')}")
print(f"order_step: {m.order_step}")

# Directly call _determine_order_start_step to see what it returns
print(f"\nCalling _determine_order_start_step() directly:")
step, reply = m._determine_order_start_step()
print(f"Returned step: {step}, reply: {reply[:80]}...")

# Now test through chat
print(f"\n=== Through chat(place order) ===")
r = m.chat("place order")
print(f"Chat returned: {r[:100]}...")
print(f"order_step after chat: {m.order_step}")
print(f"order_data['name'] after chat: {m.order_data.get('name')}")
